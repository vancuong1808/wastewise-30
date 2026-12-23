"""Hand-written ResNeXt-50 32x4d (Xie et al., CVPR 2017), trained from scratch."""
import torch
from torch import nn


class ResNeXtBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, planes, stride=1, groups=32, width_per_group=4):
        super().__init__()
        width = int(planes * (width_per_group / 64.0)) * groups
        out_channels = planes * self.expansion
        self.conv1 = nn.Conv2d(in_channels, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(out_channels)))
        self.last_bn = self.bn3

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.relu(self.bn2(self.conv2(residual)))
        residual = self.bn3(self.conv3(residual))
        return self.relu(self.shortcut(x) + residual)


class ResNeXt50(nn.Module):
    def __init__(self, num_classes=30, groups=32, width_per_group=4, blocks_per_stage=(3, 4, 6, 3)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        stages, in_channels = [], 64
        for planes, count in zip((64, 128, 256, 512), blocks_per_stage):
            stride = 1 if planes == 64 else 2
            blocks = [ResNeXtBottleneck(in_channels, planes, stride, groups, width_per_group)]
            in_channels = planes * ResNeXtBottleneck.expansion
            blocks += [ResNeXtBottleneck(in_channels, planes, 1, groups, width_per_group) for _ in range(count - 1)]
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, ResNeXtBottleneck):
                nn.init.zeros_(module.last_bn.weight)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.pool(x).flatten(1))
