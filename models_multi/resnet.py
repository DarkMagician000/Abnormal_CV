import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial

__all__ = ['ResNet', 'resnet18', 'resnet50', 'resnet101']


def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes, out_planes, kernel_size=3,
                     stride=stride, padding=1, bias=False)


def downsample_basic_block(x, planes, stride):
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    zero_pads = torch.zeros(
        out.size(0), planes - out.size(1), out.size(2), out.size(3), out.size(4),
        device=out.device,
    )
    return torch.cat([out, zero_pads], dim=1)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, tracking=True):
        super().__init__()
        self.conv1      = conv3x3x3(inplanes, planes, stride)
        self.bn1        = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.relu       = nn.ReLU(inplace=True)
        self.conv2      = conv3x3x3(planes, planes)
        self.bn2        = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, tracking=True):
        super().__init__()
        self.conv1      = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1        = nn.BatchNorm3d(planes, track_running_stats=tracking)
        self.conv2      = nn.Conv3d(planes, planes, kernel_size=3,
                                    stride=stride, padding=1, bias=False)
        self.bn2        = nn.BatchNorm3d(planes)
        self.conv3      = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3        = nn.BatchNorm3d(planes * 4, track_running_stats=tracking)
        self.relu       = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x):
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + residual)


class ResNet(nn.Module):

    def __init__(self, block, layers, sample_size, sample_duration, output_dim,
                 in_channels=1, shortcut_type='B', tracking=True, pre_train=False):
        super().__init__()
        self.inplanes = 64
        self.tracking = tracking

        self.conv1   = nn.Conv3d(in_channels, 64, kernel_size=7,
                                 stride=(1, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1     = nn.BatchNorm3d(64, track_running_stats=tracking)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)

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
                downsample = partial(downsample_basic_block,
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

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


_IN_DIM_MAP = {18: 512, 34: 512, 50: 2048, 101: 2048}


class ProjectionHead(nn.Module):
    """MLP projection head with L2 normalization."""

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
    """MLP classification head."""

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
    """Binary classification head."""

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
    if ft_portion == "complete":
        return model.parameters()

    if ft_portion == "last_layer":
        params = []
        for k, v in model.named_parameters():
            entry = {'params': v} if 'classifier' in k else {'params': v, 'lr': 0.0}
            params.append(entry)
        return params

    raise ValueError("ft_portion must be 'complete' or 'last_layer'.")


def resnet18(in_channels, **kwargs):
    """Constructs a ResNet-18 model."""
    return ResNet(BasicBlock, [2, 2, 2, 2], in_channels=in_channels, **kwargs)


def resnet50(**kwargs):
    """Constructs a ResNet-50 model."""
    return ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)


def resnet101(**kwargs):
    """Constructs a ResNet-101 model."""
    return ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
