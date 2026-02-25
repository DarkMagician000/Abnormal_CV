import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from functools import partial

__all__ = ['AMFCFBBackbone', 'amfcfb_base']


def adaptive_binarization_batch(diff, block_size=11, C=2):
    """
    Adaptive binarization using local Gaussian threshold (batch).

    Args:
        diff (Tensor): [B, 1, H, W] grayscale difference map.
        block_size (int): Size of local neighborhood (odd).
        C (int): Constant subtracted from local mean.

    Returns:
        Tensor: [B, 1, H, W] binary mask.
    """
    masks = []
    for b in range(diff.shape[0]):
        img = (diff[b, 0].cpu().numpy() * 255).clip(0, 255).astype("uint8")
        binary = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
        )
        masks.append(torch.from_numpy(binary).float() / 255.0)
    return torch.stack(masks).unsqueeze(1).to(diff.device)


class MotionForegroundExtraction(nn.Module):
    """Extracts motion foreground via adaptive binarization of frame differences."""

    def __init__(self, block_size=11, C=2):
        super().__init__()
        self.block_size = block_size
        self.C = C

    def forward(self, I_prev, I_curr):
        """
        Args:
            I_prev (Tensor): [B, 3, H, W] previous RGB frame.
            I_curr (Tensor): [B, 3, H, W] current RGB frame.

        Returns:
            motion_info (Tensor): [B, 3, H, W] motion foreground (RGB).
            mask (Tensor): [B, 1, H, W] binary foreground mask.
        """
        gray_prev = I_prev.mean(dim=1, keepdim=True)
        gray_curr = I_curr.mean(dim=1, keepdim=True)
        mask = adaptive_binarization_batch(
            torch.abs(gray_curr - gray_prev), self.block_size, self.C
        )
        return (gray_curr * mask).repeat(1, 3, 1, 1), mask


class EncoderBlock(nn.Module):
    """Double-conv encoder block."""

    def __init__(self, in_channels, out_channels, tracking=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=tracking),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=tracking),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.block(x)


class AMFCFB(nn.Module):
    """Appearance-Motion Feature Cross Fusion Block."""

    def __init__(self, features, tracking=True):
        super().__init__()
        self.conv_sub  = nn.Conv2d(features, features, 1, bias=False)
        self.conv_add  = nn.Conv2d(features, features, 1, bias=False)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(features * 2, features, 3, padding=1, bias=False),
            nn.InstanceNorm2d(features, affine=True, track_running_stats=False),
            nn.ReLU(inplace=False),
        )

    def forward(self, F_a, F_m):
        B, C, H, W = F_a.shape

        w_a  = torch.sigmoid(self.conv_sub(F_a - F_m))
        w_m  = torch.sigmoid(self.conv_add(F_a + F_m))
        f_am = w_a * F_a + w_m * F_m

        F_a_vec  = F_a.view(B, C, H * W)
        F_m_vec  = F_m.view(B, C, H * W)
        f_am_vec = f_am.view(B, C, H * W)

        attn_a    = torch.softmax(torch.bmm(F_a_vec.transpose(1, 2), f_am_vec), dim=-1)
        F_a_prime = torch.bmm(f_am_vec, attn_a.transpose(1, 2)).view(B, C, H, W)

        attn_m    = torch.softmax(torch.bmm(F_m_vec.transpose(1, 2), f_am_vec), dim=-1)
        F_m_prime = torch.bmm(f_am_vec, attn_m.transpose(1, 2)).view(B, C, H, W)

        return self.conv_fuse(torch.cat([F_a_prime, F_m_prime], dim=1)) + f_am


class MemoryModule(nn.Module):
    """Memory module for capturing latent features of normal patterns."""

    def __init__(self, feature_dim, mem_items=100):
        super().__init__()
        self.feature_dim = feature_dim
        self.mem_items   = mem_items
        self.memory      = nn.Parameter(torch.randn(mem_items, feature_dim, 1, 1))
        nn.init.kaiming_normal_(self.memory)

    def forward(self, x):
        B, C, H, W = x.shape
        K = H * W

        q      = x.view(B, C, K).permute(0, 2, 1).contiguous().view(B * K, C, 1, 1)
        q_norm = F.normalize(q, p=2, dim=1).view(B * K, C)
        m_norm = F.normalize(self.memory, p=2, dim=1).view(self.mem_items, C)

        weights    = F.softmax(torch.matmul(q_norm, m_norm.t()), dim=1)
        retrieved  = torch.matmul(weights, self.memory.view(self.mem_items, C))
        return retrieved.view(B, K, C).permute(0, 2, 1).contiguous().view(B, C, H, W)


class AMFCFBBackbone(nn.Module):
    """
    Appearance-Motion Feature Cross Fusion Backbone.

    Args:
        in_channels (int): Input channels (default: 3).
        base_features (int): Base feature size, multiplied per stage (default: 64).
        use_motion (bool): Enable motion stream (default: True).
        use_memory (bool): Enable memory module at bottleneck (default: False).
        mem_items (int): Number of memory slots (default: 100).
        tracking (bool): BatchNorm running stats tracking (default: True).
    """

    def __init__(self, in_channels=3, base_features=64, use_motion=True,
                 use_memory=False, mem_items=100, tracking=True):
        super().__init__()
        self.use_motion = use_motion
        self.use_memory = use_memory

        f1, f2, f3, f4, fb = (
            base_features, base_features * 2, base_features * 4,
            base_features * 8, base_features * 16,
        )
        pool = nn.MaxPool2d(2, 2)

        self.app_layer1     = EncoderBlock(in_channels, f1, tracking)
        self.app_layer2     = EncoderBlock(f1, f2, tracking)
        self.app_layer3     = EncoderBlock(f2, f3, tracking)
        self.app_layer4     = EncoderBlock(f3, f4, tracking)
        self.app_bottleneck = EncoderBlock(f4, fb, tracking)
        self.app_pool       = nn.MaxPool2d(2, 2)

        if use_motion:
            self.motion_extractor = MotionForegroundExtraction()
            self.mot_layer1       = EncoderBlock(3,  f1, tracking)
            self.mot_layer2       = EncoderBlock(f1, f2, tracking)
            self.mot_layer3       = EncoderBlock(f2, f3, tracking)
            self.mot_layer4       = EncoderBlock(f3, f4, tracking)
            self.mot_bottleneck   = EncoderBlock(f4, fb, tracking)
            self.mot_pool         = nn.MaxPool2d(2, 2)
            self.fusion1          = AMFCFB(f1, tracking)
            self.fusion2          = AMFCFB(f2, tracking)
            self.fusion3          = AMFCFB(f3, tracking)
            self.fusion4          = AMFCFB(f4, tracking)
            self.fusion_bottleneck = AMFCFB(fb, tracking)

        if use_memory:
            self.memory = MemoryModule(fb, mem_items)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _encode_stream(self, layers, pool, x):
        """Run 4-stage encoder and return (e1, e2, e3, e4, bottleneck)."""
        e1 = layers[0](x)
        e2 = layers[1](pool(e1))
        e3 = layers[2](pool(e2))
        e4 = layers[3](pool(e3))
        bn = layers[4](pool(e4))
        return e1, e2, e3, e4, bn

    def forward(self, x_current, x_prev=None):
        """
        Args:
            x_current (Tensor): [B, C, H, W] current frame.
            x_prev (Tensor, optional): [B, C, H, W] previous frame.

        Returns:
            Tensor: [B, feat_bottleneck, H/16, W/16] backbone features.
        """
        pool = self.app_pool
        app_layers = [
            self.app_layer1, self.app_layer2, self.app_layer3,
            self.app_layer4, self.app_bottleneck,
        ]
        _, _, _, _, app_bn = self._encode_stream(app_layers, pool, x_current)

        if not self.use_motion or x_prev is None:
            if self.use_memory:
                app_bn = app_bn + self.memory(app_bn)
            return app_bn

        motion_info, _ = self.motion_extractor(x_prev, x_current)
        mot_layers = [
            self.mot_layer1, self.mot_layer2, self.mot_layer3,
            self.mot_layer4, self.mot_bottleneck,
        ]
        _, _, _, _, mot_bn = self._encode_stream(mot_layers, self.mot_pool, motion_info)

        fused = self.fusion_bottleneck(app_bn, mot_bn)
        if self.use_memory:
            fused = fused + self.memory(fused)
        return fused


class ProjectionHead(nn.Module):
    """MLP projection head with L2 normalization for contrastive learning."""

    def __init__(self, in_dim, hidden_dim=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, out_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


class ClassificationHead(nn.Module):
    """Multi-class classification head."""

    def __init__(self, in_dim=1536, hidden_dim=256, num_classes=6):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(-1)
        return self.classifier(x)


class LinearHead(nn.Module):
    """Binary classification / regression head."""

    def __init__(self, in_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return self.net(x)


def get_fine_tuning_parameters(model, ft_portion):
    """
    Returns parameter groups for fine-tuning.

    Args:
        model: PyTorch model.
        ft_portion (str): ``"complete"`` to train all params,
            ``"last_layer"`` to freeze all except head modules.
    """
    if ft_portion == "complete":
        return model.parameters()

    if ft_portion == "last_layer":
        head_names = {"classification_head", "linear_head", "projection_head"}
        params = []
        for k, v in model.named_parameters():
            lr = None if any(n in k for n in head_names) else 0.0
            params.append({"params": v} if lr is None else {"params": v, "lr": lr})
        return params

    raise ValueError("ft_portion must be 'complete' or 'last_layer'.")


def amfcfb_base(in_channels=3, **kwargs):
    """Constructs AMFCFB-Base model (base_features=96, bottleneck=1536)."""
    return AMFCFBBackbone(in_channels=in_channels, base_features=96, **kwargs)