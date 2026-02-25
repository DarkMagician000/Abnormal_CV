import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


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
        diff = torch.abs(gray_curr - gray_prev)
        mask = adaptive_binarization_batch(diff, self.block_size, self.C)
        motion_info = (gray_curr * mask).repeat(1, 3, 1, 1)
        return motion_info, mask


class UNetEncoder(nn.Module):
    """U-Net style encoder with 4 downsampling stages and a bottleneck."""

    def __init__(self, in_channels=3, features=64):
        super().__init__()
        f = features
        self.enc1 = self._block(in_channels, f)
        self.enc2 = self._block(f,     f * 2)
        self.enc3 = self._block(f * 2, f * 4)
        self.enc4 = self._block(f * 4, f * 8)
        self.bottleneck = self._block(f * 8, f * 16)
        self.pool = nn.MaxPool2d(2, 2)

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bn = self.bottleneck(self.pool(e4))
        return {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "bottleneck": bn}


class AMFCFB(nn.Module):
    """Appearance-Motion Feature Cross Fusion Block."""

    def __init__(self, features):
        super().__init__()
        self.conv_sub = nn.Conv2d(features, features, 1)
        self.conv_add = nn.Conv2d(features, features, 1)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(features * 2, features, 3, padding=1),
            nn.InstanceNorm2d(features, affine=True, track_running_stats=False),
            nn.ReLU(inplace=False),
        )

    def forward(self, F_a, F_m):
        B, C, H, W = F_a.shape

        w_a = torch.sigmoid(self.conv_sub(F_a - F_m))
        w_m = torch.sigmoid(self.conv_add(F_a + F_m))
        f_am = w_a * F_a + w_m * F_m

        F_a_vec  = F_a.view(B, C, H * W)
        F_m_vec  = F_m.view(B, C, H * W)
        f_am_vec = f_am.view(B, C, H * W)

        attn_a   = torch.softmax(torch.bmm(F_a_vec.transpose(1, 2), f_am_vec), dim=-1)
        F_a_prime = torch.bmm(f_am_vec, attn_a.transpose(1, 2)).view(B, C, H, W)

        attn_m   = torch.softmax(torch.bmm(F_m_vec.transpose(1, 2), f_am_vec), dim=-1)
        F_m_prime = torch.bmm(f_am_vec, attn_m.transpose(1, 2)).view(B, C, H, W)

        fused = self.conv_fuse(torch.cat([F_a_prime, F_m_prime], dim=1))
        return fused + f_am


class MemoryModule(nn.Module):
    """Memory module for capturing latent features of normal patterns."""

    def __init__(self, feature_dim=1024, mem_items=100):
        super().__init__()
        self.feature_dim = feature_dim
        self.mem_items = mem_items
        self.memory = nn.Parameter(torch.randn(mem_items, feature_dim, 1, 1))
        nn.init.kaiming_normal_(self.memory)

    def forward(self, x):
        B, C, H, W = x.shape
        K = H * W

        q = x.view(B, C, K).permute(0, 2, 1).contiguous().view(B * K, C, 1, 1)
        q_norm = F.normalize(q, p=2, dim=1).view(B * K, C)
        m_norm = F.normalize(self.memory, p=2, dim=1).view(self.mem_items, C)

        weights = F.softmax(torch.matmul(q_norm, m_norm.t()), dim=1)
        retrieved = torch.matmul(weights, self.memory.view(self.mem_items, C))

        return retrieved.view(B, K, C).permute(0, 2, 1).contiguous().view(B, C, H, W)


class Decoder(nn.Module):
    """U-Net decoder with skip connections for frame reconstruction."""

    def __init__(self, features=64):
        super().__init__()
        f = features
        self.up4  = nn.ConvTranspose2d(f * 16, f * 8, 2, stride=2)
        self.dec4 = self._block(f * 16, f * 8)
        self.up3  = nn.ConvTranspose2d(f * 8,  f * 4, 2, stride=2)
        self.dec3 = self._block(f * 8,  f * 4)
        self.up2  = nn.ConvTranspose2d(f * 4,  f * 2, 2, stride=2)
        self.dec2 = self._block(f * 4,  f * 2)
        self.up1  = nn.ConvTranspose2d(f * 2,  f,     2, stride=2)
        self.dec1 = self._block(f * 2,  f)
        self.final = nn.Conv2d(f, 3, 1)

    @staticmethod
    def _block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, bottleneck, skip):
        d4 = self.dec4(torch.cat([self.up4(bottleneck), skip["e4"]], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4),         skip["e3"]], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3),         skip["e2"]], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2),         skip["e1"]], dim=1))
        return torch.sigmoid(self.final(d1))


class AMFCFBMemNet(nn.Module):
    """Full AMFCFBMem-Net: dual-encoder with memory-augmented bottleneck and U-Net decoder."""

    def __init__(self, channels=3, features=64, mem_items=100):
        super().__init__()
        self.motion_extractor    = MotionForegroundExtraction()
        self.appearance_encoder  = UNetEncoder(channels, features)
        self.motion_encoder      = UNetEncoder(channels, features)
        self.amfcfb1             = AMFCFB(features)
        self.amfcfb2             = AMFCFB(features * 2)
        self.amfcfb3             = AMFCFB(features * 4)
        self.amfcfb4             = AMFCFB(features * 8)
        self.memory              = MemoryModule(features * 16, mem_items)
        self.decoder             = Decoder(features)

    def forward(self, x_frames):
        """
        Args:
            x_frames (Tensor): [B, T, C, H, W], requires T >= 4.

        Returns:
            output (Tensor): [B, 3, H, W] reconstructed frame.
            aux (dict): auxiliary outputs for loss computation.
        """
        B, T, C, H, W = x_frames.shape
        if T < 4:
            raise ValueError(f"Need at least 4 frames, got {T}.")

        app_feats = self.appearance_encoder(x_frames[:, -1])

        motion_frames = [
            self.motion_extractor(x_frames[:, t], x_frames[:, t + 1])[0]
            for t in range(T - 1)
        ]
        motion_frame = torch.stack(motion_frames).mean(dim=0)
        mot_feats = self.motion_encoder(motion_frame)

        skip = {
            "e1": self.amfcfb1(app_feats["e1"], mot_feats["e1"]),
            "e2": self.amfcfb2(app_feats["e2"], mot_feats["e2"]),
            "e3": self.amfcfb3(app_feats["e3"], mot_feats["e3"]),
            "e4": self.amfcfb4(app_feats["e4"], mot_feats["e4"]),
        }

        bottleneck = app_feats["bottleneck"]
        memory_out = self.memory(bottleneck)
        output = self.decoder(bottleneck + memory_out, skip)

        return output, {"motion_frame": motion_frame, "bottleneck": bottleneck, "memory_out": memory_out}


class AMFCFBBackbone(nn.Module):
    """Feature extraction backbone (no decoder). Optionally fuses appearance and motion."""

    def __init__(self, channels=3, features=64, use_motion=True):
        super().__init__()
        self.use_motion         = use_motion
        self.appearance_encoder = UNetEncoder(channels, features)

        if use_motion:
            self.motion_extractor = MotionForegroundExtraction()
            self.motion_encoder   = UNetEncoder(channels, features)
            self.fusion1          = AMFCFB(features)
            self.fusion2          = AMFCFB(features * 2)
            self.fusion3          = AMFCFB(features * 4)
            self.fusion4          = AMFCFB(features * 8)
            self.fusion_bottleneck = AMFCFB(features * 16)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_current, x_prev=None):
        app_feats = self.appearance_encoder(x_current)

        if x_prev is None or not self.use_motion:
            return app_feats["bottleneck"]

        motion_info, _ = self.motion_extractor(x_prev, x_current)
        mot_feats = self.motion_encoder(motion_info)
        return self.fusion_bottleneck(app_feats["bottleneck"], mot_feats["bottleneck"])


class ProjectionHead(nn.Module):
    """MLP projection head with L2 normalization."""

    def __init__(self, in_dim, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


class LinearHead(nn.Module):
    """Binary classification head."""

    def __init__(self, feature_dim=64, MLP_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, MLP_dim),
            nn.ReLU(inplace=False),
            nn.Linear(MLP_dim, 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return self.net(x)


class ClassificationHead(nn.Module):
    """Multi-class classification head."""

    def __init__(self, output_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(inplace=False),
            nn.Linear(256, output_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return self.net(x)


def get_fine_tuning_parameters_amfcfb(model, ft_portion):
    """
    Returns parameter groups for fine-tuning.

    Args:
        model: PyTorch model.
        ft_portion (str): ``"complete"`` to train all params,
            ``"last_layer"`` to freeze all except classification heads.
    """
    if ft_portion == "complete":
        return model.parameters()

    if ft_portion == "last_layer":
        head_names = {"classification_head", "linear_head"}
        params = []
        for k, v in model.named_parameters():
            lr = None if any(n in k for n in head_names) else 0.0
            params.append({"params": v} if lr is None else {"params": v, "lr": lr})
        return params

    raise ValueError("ft_portion must be 'complete' or 'last_layer'.")