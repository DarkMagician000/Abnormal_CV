import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

__all__ = [
    'R2Plus1DBackbone', 'r2plus1d_34',
    'ProjectionHead', 'ClassificationHead', 'LinearHead',
]


def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes, out_planes, kernel_size=3,
                     stride=stride, padding=1, bias=False)


class SpatioTemporalConv(nn.Module):
    """(2+1)D convolution: spatial (1×d×d) followed by temporal (t×1×1)."""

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


class BasicBlock(nn.Module):
    """Basic (2+1)D residual block."""
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, tracking=True):
        super().__init__()
        self.st_conv1 = SpatioTemporalConv(inplanes, planes, kernel_size=3,
                                           stride=stride, padding=1)
        self.spatial_conv2 = nn.Conv3d(planes, planes, kernel_size=(1, 3, 3),
                                       padding=(0, 1, 1), bias=False)
        self.bn2            = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.temporal_conv2 = nn.Conv3d(planes, planes, kernel_size=(3, 1, 1),
                                        padding=(1, 0, 0), bias=False)
        self.bn3            = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.relu           = nn.ReLU(inplace=True)
        self.downsample     = downsample
        self.stride         = stride

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.st_conv1(x)
        out = self.relu(self.bn2(self.spatial_conv2(out)))
        out = self.bn3(self.temporal_conv2(out))
        return self.relu(out + residual)


class Bottleneck(nn.Module):
    """Bottleneck (2+1)D residual block."""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, tracking=True):
        super().__init__()
        self.conv1      = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1        = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.st_conv    = SpatioTemporalConv(planes, planes, kernel_size=3,
                                             stride=stride, padding=1)
        self.conv3      = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3        = nn.BatchNorm3d(planes * 4, track_running_stats=tracking)
        self.relu       = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.st_conv(out)
        out = self.bn3(self.conv3(out))
        return self.relu(out + residual)


class R2Plus1DBackbone(nn.Module):

    def __init__(self, block, layers, sample_size, sample_duration, output_dim,
                 in_channels=3, shortcut_type='B', tracking=True, pre_train=False):
        super().__init__()
        self.inplanes = 64
        self.tracking = tracking

        self.conv1_spatial = nn.Conv3d(
            in_channels, 64, kernel_size=(1, 7, 7),
            stride=(1, 2, 2), padding=(0, 3, 3), bias=False,
        )
        self.bn1 = nn.BatchNorm3d(64, track_running_stats=tracking)
        self.conv1_temporal = nn.Conv3d(
            64, 64, kernel_size=(3, 1, 1),
            stride=(1, 1, 1), padding=(1, 0, 0), bias=False,
        )
        self.bn2     = nn.BatchNorm3d(64, track_running_stats=tracking)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.layer1 = self._make_layer(block, 64,  layers[0], shortcut_type)
        self.layer2 = self._make_layer(block, 128, layers[1], shortcut_type, stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], shortcut_type, stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], shortcut_type, stride=2)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion, stride=stride)
            else:
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * block.expansion,
                              kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm3d(planes * block.expansion,
                                   track_running_stats=self.tracking),
                )

        layers = [block(self.inplanes, planes, stride, downsample, tracking=self.tracking)]
        self.inplanes = planes * block.expansion
        layers += [block(self.inplanes, planes, tracking=self.tracking) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    @staticmethod
    def _downsample_basic_block(x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(
            out.size(0), planes - out.size(1), out.size(2), out.size(3), out.size(4),
            device=out.device,
        )
        return torch.cat([out, zero_pads], dim=1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1_spatial(x)))
        x = self.relu(self.bn2(self.conv1_temporal(x)))
        x = self.maxpool(x)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


_IN_DIM_MAP = {18: 512, 34: 512, 50: 2048, 101: 2048}


class ProjectionHead(nn.Module):
    """MLP projection head with L2 normalization for contrastive learning."""

    def __init__(self, output_dim, model_depth):
        super().__init__()
        in_dim = _IN_DIM_MAP.get(model_depth)
        if in_dim is None:
            raise ValueError(f"Unsupported model_depth: {model_depth}")
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(inplace=True),
                                 nn.Linear(256, output_dim))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


class ClassificationHead(nn.Module):
    """MLP classification head for action recognition."""

    def __init__(self, output_dim, model_depth):
        super().__init__()
        in_dim = _IN_DIM_MAP.get(model_depth)
        if in_dim is None:
            raise ValueError(f"Unsupported model_depth: {model_depth}")
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(inplace=True),
                                 nn.Linear(256, output_dim))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                m.bias.data.fill_(0.01)

    def forward(self, x):
        return self.net(x)


class LinearHead(nn.Module):
    """Binary classification head with sigmoid activation."""

    def __init__(self, MLP_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, MLP_dim),
            nn.ReLU(inplace=True),
            nn.Linear(MLP_dim, 1),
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
            ``"last_layer"`` to freeze all except ``classifier`` / ``fc`` modules.
    """
    if ft_portion == "complete":
        return model.parameters()

    if ft_portion == "last_layer":
        head_names = {"classifier", "fc"}
        params = []
        for k, v in model.named_parameters():
            lr = None if any(n in k for n in head_names) else 0.0
            params.append({"params": v} if lr is None else {"params": v, "lr": lr})
        return params

    raise ValueError("ft_portion must be 'complete' or 'last_layer'.")


def r2plus1d_34(in_channels=3, **kwargs):
    """Constructs a R2Plus1D-34 backbone."""
    return R2Plus1DBackbone(BasicBlock, [3, 4, 6, 3], in_channels=in_channels, **kwargs)