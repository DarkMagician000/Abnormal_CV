"""
MFCF Network for Infrared Video Human Behavior Recognition.
Based on: "Multilevel features cascade fusion network for infrared video human behavior recognition"
(Huiyan Han et al., 2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NonLocalAttention(nn.Module):
    """
    Non-local attention module (Section 2.3).

    Computes global context via Q, K, V projections:
    A = softmax(Q^T K / alpha),  F_out = W(V A^T) + F_in

    Args:
        in_channels (int): Number of input channels.
        inter_channels (int, optional): Intermediate channels (default: in_channels // 2).
    """

    def __init__(self, in_channels, inter_channels=None):
        super().__init__()
        inter_channels = max(inter_channels or in_channels // 2, 1)
        self.inter_channels = inter_channels

        self.query_conv = nn.Conv3d(in_channels, inter_channels, kernel_size=1)
        self.key_conv   = nn.Conv3d(in_channels, inter_channels, kernel_size=1)
        self.value_conv = nn.Conv3d(in_channels, inter_channels, kernel_size=1)
        self.out_conv   = nn.Conv3d(inter_channels, in_channels, kernel_size=1)
        self.alpha      = nn.Parameter(torch.ones(1))

    def forward(self, x):
        B, C, T, H, W = x.size()
        C_ = self.inter_channels

        Q = self.query_conv(x).view(B, C_, -1)
        K = self.key_conv(x).view(B, C_, -1)
        V = self.value_conv(x).view(B, C_, -1)

        attn = F.softmax(torch.bmm(Q.permute(0, 2, 1), K) / self.alpha, dim=-1)
        out  = torch.bmm(V, attn.permute(0, 2, 1)).view(B, C_, T, H, W)
        return self.out_conv(out) + x


class DepthwiseFeaturesFusion(nn.Module):
    """
    Depthwise Features Fusion (DWFF) module (Section 2.4).

    Fuses two resolution levels:
      F_fused = Downsample(F1) + F2
      S = sigmoid(V1) * F1_down + sigmoid(V2) * F2

    Args:
        channels (int): Feature channels.
        n_dwconv (int): Number of depthwise conv layers (default: 3).
    """

    def __init__(self, channels, n_dwconv=3):
        super().__init__()
        self.dw_convs = nn.ModuleList([
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, stride=2)
            for _ in range(n_dwconv)
        ])
        self.conv1    = nn.Conv3d(channels, channels // 8, kernel_size=1)
        self.relu     = nn.LeakyReLU(0.2, inplace=True)
        self.conv2_v1 = nn.Conv3d(channels // 8, channels, kernel_size=1)
        self.conv2_v2 = nn.Conv3d(channels // 8, channels, kernel_size=1)

    def forward(self, F1, F2):
        F1_down = F.interpolate(F1, size=F2.shape[2:], mode="trilinear", align_corners=False)
        F_fused = F1_down + F2

        Z = F_fused
        for dw in self.dw_convs:
            Z = dw(Z)
        Z = self.relu(self.conv1(Z))

        V1 = F.interpolate(self.conv2_v1(Z), size=F_fused.shape[2:], mode="trilinear", align_corners=False)
        V2 = F.interpolate(self.conv2_v2(Z), size=F_fused.shape[2:], mode="trilinear", align_corners=False)

        return torch.sigmoid(V1) * F1_down + torch.sigmoid(V2) * F2


class SpatioTemporalConv(nn.Module):
    """
    (2+1)D convolution: spatial (1×d×d) followed by temporal (t×1×1).
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.spatial_conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=(1, kernel_size, kernel_size),
            stride=(1, stride, stride),
            padding=(0, padding, padding),
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.temporal_conv = nn.Conv3d(
            out_channels, out_channels,
            kernel_size=(3, 1, 1),
            stride=(stride, 1, 1),
            padding=(1, 0, 0),
            bias=False,
        )
        self.bn2  = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.spatial_conv(x)))
        x = self.relu(self.bn2(self.temporal_conv(x)))
        return x


class R2Plus1DBlock(nn.Module):
    """
    Residual (2+1)D bottleneck block (Table 1).
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        mid = out_channels // 4

        self.conv1   = nn.Conv3d(in_channels, mid, kernel_size=1, bias=False)
        self.bn1     = nn.BatchNorm3d(mid)
        self.st_conv = SpatioTemporalConv(mid, mid, kernel_size=3, stride=stride, padding=1)
        self.conv3   = nn.Conv3d(mid, out_channels, kernel_size=1, bias=False)
        self.bn3     = nn.BatchNorm3d(out_channels)
        self.relu    = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1,
                          stride=(stride, stride, stride), bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.st_conv(out)
        out = self.bn3(self.conv3(out))

        return self.relu(out + residual)


class R2Plus1DBackbone(nn.Module):
    """
    R2Plus1D-34 backbone (Section 2.1, Table 1).

    Returns F1–F4 feature maps from Layer1–4 for MFCF fusion.
    """

    def __init__(self):
        super().__init__()
        self.conv1_spatial = nn.Conv3d(
            3, 64, kernel_size=(1, 7, 7), stride=(1, 2, 2), padding=(0, 3, 3), bias=False
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.conv1_temporal = nn.Conv3d(
            64, 64, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), bias=False
        )
        self.bn2     = nn.BatchNorm3d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.layer1 = self._make_layer(64,  64,  num_blocks=3, stride=1)
        self.layer2 = self._make_layer(64,  128, num_blocks=4, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=6, stride=2)
        self.layer4 = self._make_layer(256, 512, num_blocks=3, stride=2)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [R2Plus1DBlock(in_channels, out_channels, stride)]
        layers += [R2Plus1DBlock(out_channels, out_channels) for _ in range(1, num_blocks)]
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x  = self.relu(self.bn1(self.conv1_spatial(x)))
        x  = self.relu(self.bn2(self.conv1_temporal(x)))
        x  = self.maxpool(x)
        F1 = self.layer1(x)
        F2 = self.layer2(F1)
        F3 = self.layer3(F2)
        F4 = self.layer4(F3)
        return F1, F2, F3, F4


class MFCFNetwork(nn.Module):
    """
    Multilevel Features Cascade Fusion Network (Section 2.2, Fig. 3).

    Fusion pipeline:
      1. Non-local attention on F1, F2, F3
      2. DWFF: F1 + F2 → F12,  F2 + F3 → F23
      3. Non-local attention on F12, F23
      4. DWFF: F12 + F23 → F123
      5. Concat F123 with F4 → 1×1×1 conv → classifier

    Args:
        num_classes (int): Number of action categories.
    """

    def __init__(self, num_classes):
        super().__init__()
        self.backbone = R2Plus1DBackbone()

        self.nl_F1 = NonLocalAttention(64)
        self.nl_F2 = NonLocalAttention(128)
        self.nl_F3 = NonLocalAttention(256)

        self.adapt_F1_to_128  = nn.Conv3d(64,  128, kernel_size=1)
        self.dwff_12          = DepthwiseFeaturesFusion(128, n_dwconv=3)

        self.adapt_F2_to_256  = nn.Conv3d(128, 256, kernel_size=1)
        self.dwff_23          = DepthwiseFeaturesFusion(256, n_dwconv=3)

        self.nl_F12 = NonLocalAttention(128)
        self.nl_F23 = NonLocalAttention(256)

        self.adapt_F12_to_256 = nn.Conv3d(128, 256, kernel_size=1)
        self.dwff_123         = DepthwiseFeaturesFusion(256, n_dwconv=3)

        self.concat_conv = nn.Sequential(
            nn.Conv3d(768, 512, kernel_size=1),
            nn.BatchNorm3d(512),
            nn.ReLU(inplace=True),
        )
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout     = nn.Dropout(0.5)
        self.fc          = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        Args:
            x (Tensor): [B, 3, T, 112, 112]

        Returns:
            logits (Tensor): [B, num_classes]
        """
        F1, F2, F3, F4 = self.backbone(x)

        F1_nl = self.nl_F1(F1)
        F2_nl = self.nl_F2(F2)
        F3_nl = self.nl_F3(F3)

        F12  = self.dwff_12(self.adapt_F1_to_128(F1_nl), F2_nl)
        F23  = self.dwff_23(self.adapt_F2_to_256(F2_nl), F3_nl)

        F12_nl  = self.nl_F12(F12)
        F23_nl  = self.nl_F23(F23)

        F123 = self.dwff_123(self.adapt_F12_to_256(F12_nl), F23_nl)

        F123_pooled = F.adaptive_avg_pool3d(F123, output_size=F4.shape[2:])
        F_concat    = self.concat_conv(torch.cat([F123_pooled, F4], dim=1))

        features = self.global_pool(F_concat).flatten(1)
        return self.fc(self.dropout(features))


def build_mfcf_model(num_classes, pretrained_backbone=False):
    """
    Build and return a MFCFNetwork.

    Args:
        num_classes (int): Number of action classes.
        pretrained_backbone (bool): If True, prints instructions for loading pretrained weights.

    Returns:
        MFCFNetwork
    """
    model = MFCFNetwork(num_classes)
    if pretrained_backbone:
        print(
            "Note: load pretrained R2Plus1D weights via "
            "torchvision.models.video.r2plus1d_18(pretrained=True) "
            "and transfer compatible layers to backbone."
        )
    return model