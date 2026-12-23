"""Hand-written Res2Net-50 26w 4s (Gao et al., TPAMI 2021), trained from scratch."""
import math
import torch
from torch import nn


class Bottle2neck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, planes, stride=1, base_width=26, scale=4, stype="normal"):
        super().__init__()
        assert scale >= 1 and stype in ("normal", "stage")
        width = int(math.floor(planes * (base_width / 64.0)))
        out_channels = planes * self.expansion
        self.width = width
        self.scale = scale
        self.stype = stype
        self.nums = 1 if scale == 1 else scale - 1

        self.conv1 = nn.Conv2d(in_channels, width * scale, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width * scale)
        if stype == "stage":
            self.pool = nn.AvgPool2d(kernel_size=3, stride=stride, padding=1)
        self.convs = nn.ModuleList([
            nn.Conv2d(width, width, 3, stride=stride, padding=1, bias=False)
            for _ in range(self.nums)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(self.nums)])
        self.conv3 = nn.Conv2d(width * scale, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(out_channels)))
        self.last_bn = self.bn3

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        spx = torch.split(out, self.width, dim=1)
        parts = []
        sp = None
        for i in range(self.nums):
            sp = spx[i] if (i == 0 or self.stype == "stage") else (sp + spx[i])
            sp = self.relu(self.bns[i](self.convs[i](sp)))
            parts.append(sp)
        if self.scale != 1:
            parts.append(self.pool(spx[self.nums]) if self.stype == "stage" else spx[self.nums])
        out = torch.cat(parts, dim=1)
        out = self.bn3(self.conv3(out))
        return self.relu(self.shortcut(x) + out)


class Res2Net50(nn.Module):
    def __init__(self, num_classes=30, base_width=26, scale=4, blocks_per_stage=(3, 4, 6, 3)):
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
            blocks = [Bottle2neck(in_channels, planes, stride, base_width, scale, stype="stage")]
            in_channels = planes * Bottle2neck.expansion
            blocks += [Bottle2neck(in_channels, planes, 1, base_width, scale, stype="normal")
                       for _ in range(count - 1)]
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, Bottle2neck):
                nn.init.zeros_(module.last_bn.weight)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.pool(x).flatten(1))
