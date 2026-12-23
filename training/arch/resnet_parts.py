import math
import torch
from torch import nn
from torch.nn import functional as F


def shortcut(in_channels, out_channels, stride, arch=()):
    if in_channels == out_channels and stride == 1:
        return nn.Identity()
    if "d" in arch and stride > 1:   # ResNet-D: làm mịn bằng AvgPool rồi mới conv 1x1 stride 1, không bỏ 3/4 vị trí
        return nn.Sequential(nn.AvgPool2d(2, 2, ceil_mode=True, count_include_pad=False),
                             nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                         nn.BatchNorm2d(out_channels))


class ECA(nn.Module):
    # Efficient Channel Attention (Wang et al., 2020): conv1d trên vector kênh sau GAP, kernel k theo số kênh
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        self.k = t if t % 2 else t + 1
        # Tham số 1-D, đệm lên bội số của 4 phần tử (chỉ k phần tử đầu được dùng, phần đệm không có gradient):
        # nn.DataParallel (Kaggle T4 x2) gây "CUDA error: misaligned address" khi sao chép tham số quá nhỏ/lẻ sang GPU thứ hai.
        weight = torch.zeros(-(-self.k // 4) * 4)
        weight[:self.k].uniform_(-1 / math.sqrt(self.k), 1 / math.sqrt(self.k))
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1).flatten(1).float()
        # conv1d viết tay bằng tổng dịch: F.conv1d fp16 với kernel 3-5 phần tử gây "CUDA error: misaligned address" trên T4 (Kaggle)
        yp = F.pad(y, (self.k // 2, self.k // 2))
        y = sum(self.weight.float()[i] * yp[:, i:i + y.shape[1]] for i in range(self.k))
        return x * torch.sigmoid(y).to(x.dtype)[:, :, None, None]


class SE(nn.Module):
    # Squeeze-and-Excitation (Hu et al., 2018): GAP -> FC(c, c/16) -> ReLU -> FC(c/16, c) -> sigmoid
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(4, (channels // reduction + 3) // 4 * 4)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1).flatten(1)
        y = torch.sigmoid(self.fc2(F.relu(self.fc1(y), inplace=True)))
        return x * y[:, :, None, None]


def drop_path(x, p, training):
    # Stochastic depth theo mẫu: bỏ cả nhánh residual của một ảnh với xác suất p, chia (1-p) khi giữ
    if p == 0.0 or not training:
        return x
    keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - p)
    return x * keep / (1 - p)


class GeM(nn.Module):
    # One shared exponent; fp32 keeps powers/reductions finite under AMP.
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([3.0, 0.0, 0.0, 0.0]))  # 4 phần tử (chỉ p[0] dùng) vì lý do căn lề như ECA

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            p = self.p[0].clamp(min=1e-6)
            return F.adaptive_avg_pool2d(x.float().clamp(min=1e-6).pow(p), 1).pow(1 / p)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, arch=()):
        super().__init__()
        self.out_channels = channels
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = shortcut(in_channels, channels, stride, arch)
        self.last_bn = self.bn2

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        return self.relu(self.shortcut(x) + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, arch=()):
        super().__init__()
        self.out_channels = channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, self.out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = shortcut(in_channels, self.out_channels, stride, arch)
        self.last_bn = self.bn3
        self.eca = ECA(self.out_channels) if "eca" in arch else nn.Identity()
        self.se = SE(self.out_channels) if "se" in arch else nn.Identity()
        self.drop_path_p = 0.0

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.relu(self.bn2(self.conv2(residual)))
        residual = drop_path(self.se(self.eca(self.bn3(self.conv3(residual)))), self.drop_path_p, self.training)
        return self.relu(self.shortcut(x) + residual)


class GroupedBottleneck(Bottleneck):
    """ResNeXt 32x4d bottleneck (grouped 3x3) with the same arch flags (d shortcut, se, droppath) as Bottleneck."""

    def __init__(self, in_channels, channels, stride=1, arch=(), groups=32, width_per_group=4):
        super().__init__(in_channels, channels, stride, arch)
        width = int(channels * (width_per_group / 64.0)) * groups
        self.conv1 = nn.Conv2d(in_channels, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, self.out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.out_channels)
        self.last_bn = self.bn3


class ResNet(nn.Module):
    def __init__(self, block, blocks_per_stage, num_classes, arch=(), drop_path_max=0.1, fc_dropout=0.2):
        super().__init__()
        if "d" in arch:   # ResNet-C: ba conv 3x3 thay conv 7x7
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
        stages, in_channels = [], 64
        for channels, count in zip((64, 128, 256, 512), blocks_per_stage):
            stride = 1 if channels == 64 else 2
            blocks = [block(in_channels, channels, stride, arch)]
            in_channels = channels * block.expansion
            blocks += [block(in_channels, channels, arch=arch) for _ in range(count - 1)]
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        if "droppath" in arch:   # tuyến tính từ 0 (block đầu) tới DROP_PATH_MAX (block cuối)
            all_blocks = [b for stage in stages for b in stage]
            for i, b in enumerate(all_blocks):
                b.drop_path_p = drop_path_max * i / max(1, len(all_blocks) - 1) if isinstance(b, Bottleneck) else 0.0
        self.pool = GeM() if "gem" in arch else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(fc_dropout) if "dropout" in arch else nn.Identity()
        self.multi_scale = "ms" in arch
        if self.multi_scale:
            self.stage3_head = nn.Sequential(
                nn.Conv2d(256 * block.expansion, 256, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                GeM() if "gem" in arch else nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(in_channels + (256 if self.multi_scale else 0), num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (BasicBlock, Bottleneck)):
                nn.init.zeros_(module.last_bn.weight)

    def forward(self, x):
        x = self.stem(x)
        x3 = self.layer3(self.layer2(self.layer1(x)))
        features = self.pool(self.layer4(x3)).flatten(1)
        if self.multi_scale:
            features = torch.cat((features, self.stage3_head(x3).flatten(1)), dim=1)
        return self.fc(self.dropout(features))


