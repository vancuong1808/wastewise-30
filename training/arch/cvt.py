"""CvT-13 from microsoft/CvT's cls_cvt.py and cvt-13-224x224.yaml.

No positional embedding; attention scale follows the repo's full dim, not head dim.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .resnet_parts import drop_path


class CvTLayerNorm(nn.LayerNorm):
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.layer_norm(x.float(), self.normalized_shape, self.weight, self.bias, self.eps).to(x.dtype)


class CvTAttention(nn.Module):
    def __init__(self, dim, heads, has_cls):
        super().__init__()
        self.heads, self.has_cls, self.scale = heads, has_cls, dim ** -0.5
        self.conv = nn.ModuleList(nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=stride, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim)) for stride in (1, 2, 2))
        self.linear = nn.ModuleList(nn.Linear(dim, dim, bias=True) for _ in range(3))
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens, h, w):
        batch, _, dim = tokens.shape
        spatial = tokens[:, 1:] if self.has_cls else tokens
        image = spatial.transpose(1, 2).reshape(batch, dim, h, w)
        qkv = []
        for conv, linear in zip(self.conv, self.linear):
            x = conv(image).flatten(2).transpose(1, 2)
            if self.has_cls:
                x = torch.cat((tokens[:, :1], x), dim=1)
            qkv.append(linear(x).reshape(batch, -1, self.heads, dim // self.heads).transpose(1, 2))
        q, k, v = qkv
        # SDPA preserves repo scaling while avoiding a materialized 3136x784 attention map.
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scale)
        return self.proj(x.transpose(1, 2).reshape(batch, -1, dim))


class CvTBlock(nn.Module):
    def __init__(self, dim, heads, has_cls, drop_rate):
        super().__init__()
        self.norm1, self.norm2 = CvTLayerNorm(dim), CvTLayerNorm(dim)
        self.attn = CvTAttention(dim, heads, has_cls)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop_rate = drop_rate

    def forward(self, x, h, w):
        x = x + drop_path(self.attn(self.norm1(x), h, w), self.drop_rate, self.training)
        return x + drop_path(self.mlp(self.norm2(x)), self.drop_rate, self.training)


class CvTStage(nn.Module):
    def __init__(self, cin, dim, kernel, stride, padding, depth, heads, has_cls, drop_rate):
        super().__init__()
        self.embed = nn.Conv2d(cin, dim, kernel, stride=stride, padding=padding)
        self.norm = CvTLayerNorm(dim)
        # Store 1-D so the project's ndim-based groups do not decay the cls token.
        self.cls_token = nn.Parameter(torch.zeros(dim)) if has_cls else None
        rates = torch.linspace(0, drop_rate, depth).tolist()
        self.blocks = nn.ModuleList(CvTBlock(dim, heads, has_cls, rate) for rate in rates)
        if has_cls:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.embed(x)
        batch, dim, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        if self.cls_token is not None:
            x = torch.cat((self.cls_token.reshape(1, 1, dim).expand(batch, -1, -1), x), dim=1)
        for block in self.blocks:
            x = block(x, h, w)
        cls = x[:, 0] if self.cls_token is not None else None
        spatial = x[:, 1:] if self.cls_token is not None else x
        return spatial.transpose(1, 2).reshape(batch, dim, h, w), cls


class CvT13(nn.Module):
    def __init__(self, num_classes=30, drop_path_rate=0.1):
        super().__init__()
        self.stages = nn.ModuleList([
            CvTStage(3, 64, 7, 4, 2, 1, 1, False, 0),
            CvTStage(64, 192, 3, 2, 1, 2, 3, False, 0),
            CvTStage(192, 384, 3, 2, 1, 10, 6, True, drop_path_rate)])
        self.norm = CvTLayerNorm(384)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.head = nn.Linear(384, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)

    def forward(self, x):
        for stage in self.stages:
            x, cls = stage(x)
        return self.head(self.norm(cls))
