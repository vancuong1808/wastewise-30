from .resnet_parts import ResNet, BasicBlock, Bottleneck
from .regnety import RegNetY4GF
from .inceptionnext import InceptionNeXtTiny
from .cvt import CvT13


def create_model(name, num_classes=30, arch=(), drop_path_max=0.1, model_drop_path=None, fc_dropout=0.2):
    arch = frozenset(arch)
    if not arch <= {"d", "eca", "droppath", "dropout", "gem", "ms"}:
        raise ValueError(f"Unknown architecture flags: {arch}")
    if not 0 <= drop_path_max < 1 or (model_drop_path is not None and not 0 <= model_drop_path < 1):
        raise ValueError("DropPath must be in [0, 1)")
    specs = {"resnet18": (BasicBlock, (2, 2, 2, 2)),
             "resnet34": (BasicBlock, (3, 4, 6, 3)),
             "resnet50": (Bottleneck, (3, 4, 6, 3))}
    if name in specs:
        return ResNet(*specs[name], num_classes, arch, drop_path_max, fc_dropout)
    if arch:
        raise ValueError("WASTE30_ARCH flags apply to ResNets only")
    if name == "regnety4gf":
        return RegNetY4GF(num_classes)
    if name == "inceptionnext_tiny":
        return InceptionNeXtTiny(num_classes, 0.0 if model_drop_path is None else model_drop_path)
    if name == "cvt13":
        return CvT13(num_classes, 0.1 if model_drop_path is None else model_drop_path)
    raise ValueError(f"Unknown model: {name}")
