import math
import torch
from torch import nn
from torch.nn import functional as F


def _reg_unit(a, b, k, stride=1, groups=1, relu=True):
    layers = [nn.Conv2d(a, b, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(b)]
    return nn.Sequential(*(layers + ([nn.ReLU(inplace=True)] if relu else [])))


class RegNetYBlock(nn.Module):
    # X block + SE (Y): 1x1 -> 3x3 group (stride) -> SE -> 1x1; SE rộng cs = round(cin / 4), gate nhân lên kênh bottleneck
    def __init__(self, cin, cout, stride, group_width=64):
        super().__init__()
        cb, cs = cout, round(cin * 0.25)
        self.pre = nn.Sequential(_reg_unit(cin, cb, 1), _reg_unit(cb, cb, 3, stride, cb // group_width))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cb, cs, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(cs, cb, 1), nn.Sigmoid())
        self.post = _reg_unit(cb, cout, 1, relu=False)
        self.skip = _reg_unit(cin, cout, 1, stride, relu=False) if stride != 1 or cin != cout else nn.Identity()

    def forward(self, x):
        z = self.pre(x)
        return torch.relu(self.post(z * self.gate(z)) + self.skip(x))


class RegNetY4GF(nn.Module):
    def __init__(self, num_classes, widths=(128, 192, 512, 1088), depths=(2, 6, 12, 2)):
        super().__init__()
        layers, cin = [_reg_unit(3, 32, 3, 2)], 32
        for cout, count in zip(widths, depths):
            for i in range(count):
                layers.append(RegNetYBlock(cin, cout, 2 if i == 0 else 1))
                cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():   # init pycls: conv N(0, sqrt(2 / (k*k*cout))), fc N(0, 0.01)
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / (m.kernel_size[0] * m.kernel_size[1] * m.out_channels)))
        nn.init.normal_(self.fc.weight, 0.0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


