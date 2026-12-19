"""InceptionNeXt-T, independent PyTorch implementation of sail-sg/inceptionnext.

Source: https://github.com/sail-sg/inceptionnext/blob/main/models/inceptionnext.py
"""
import torch
from torch import nn
import torch.nn.functional as F
from .resnet_parts import drop_path


class InceptionDWConv2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        branch = channels // 8
        self.splits = (channels - 3 * branch, branch, branch, branch)
        self.square = nn.Conv2d(branch, branch, 3, padding=1, groups=branch)
        self.horizontal = nn.Conv2d(branch, branch, (1, 11), padding=(0, 5), groups=branch)
        self.vertical = nn.Conv2d(branch, branch, (11, 1), padding=(5, 0), groups=branch)

    def forward(self, x):
        identity, square, horizontal, vertical = x.split(self.splits, dim=1)
        return torch.cat((identity, self.square(square), self.horizontal(horizontal), self.vertical(vertical)), dim=1)


class InceptionNeXtBlock(nn.Module):
    def __init__(self, channels, mlp_ratio, drop_rate):
        super().__init__()
        self.mixer = InceptionDWConv2d(channels)
        self.norm = nn.BatchNorm2d(channels)
        hidden = channels * mlp_ratio
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))
        self.drop_rate = drop_rate

    def forward(self, x):
        residual = self.mlp(self.norm(self.mixer(x))) * self.gamma[None, :, None, None]
        return x + drop_path(residual, self.drop_rate, self.training)


class InceptionNeXtTiny(nn.Module):
    def __init__(self, num_classes=30, drop_path_rate=0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), nn.BatchNorm2d(96))
        stages, previous, index = [], 96, 0
        rates = torch.linspace(0, drop_path_rate, 18).tolist()
        for width, depth, ratio in zip((96, 192, 384, 768), (3, 3, 9, 3), (4, 4, 4, 3)):
            layers = [] if width == previous else [nn.BatchNorm2d(previous), nn.Conv2d(previous, width, 2, stride=2)]
            for _ in range(depth):
                layers.append(InceptionNeXtBlock(width, ratio, rates[index]))
                index += 1
            stages.append(nn.Sequential(*layers))
            previous = width
        self.stages = nn.Sequential(*stages)
        # Official head is an MLP (ratio 3), not a single classifier.
        self.head = nn.Sequential(nn.Linear(768, 2304), nn.GELU(), nn.LayerNorm(2304, eps=1e-6),
                                  nn.Linear(2304, num_classes))
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.stages(self.stem(x)), 1).flatten(1))
