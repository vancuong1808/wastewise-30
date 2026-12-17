"""Đo độ rộng của nghiệm: nhiễu trọng số theo hướng ngẫu nhiên chuẩn hóa theo filter (Li et al. 2018)
rồi xem loss tăng bao nhiêu. BN và bias giữ nguyên. Chạy từ thư mục gốc dự án:

    python training/probe_flatness.py <thư mục ra> <checkpoint.pt> [<checkpoint.pt> ...]
"""
import csv
import json
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHAS = (-1.0, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
DIRECTIONS = 5          # cùng hướng (cùng seed sinh) cho mọi checkpoint cùng kiến trúc
NATIVE, CROP, BATCH = 256, 224, 64
DATA = Path("data/final/waste30-clean")

# Lấy đúng định nghĩa ResNet từ notebook train
notebook = json.load(open("training/waste30-clean-resnet.ipynb", encoding="utf-8"))
model_source = next("".join(c["source"]) for c in notebook["cells"] if "class Bottleneck" in "".join(c["source"]))
NUM_CLASSES, ARCHS = 30, ()
exec(model_source)


def load(rel):
    with Image.open(DATA / rel.removeprefix("package/")) as image:
        rgb = image.convert("RGB")
    if rgb.size != (NATIVE, NATIVE):
        scale = NATIVE / min(rgb.size)
        w, h = max(NATIVE, round(rgb.width * scale)), max(NATIVE, round(rgb.height * scale))
        rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
        left, top = (w - NATIVE) // 2, (h - NATIVE) // 2
        rgb = rgb.crop((left, top, left + NATIVE, top + NATIVE))
    edge = (NATIVE - CROP) // 2
    return np.asarray(rgb, dtype=np.uint8)[edge:edge + CROP, edge:edge + CROP]


rows = list(csv.DictReader(open("results/shared/split.csv", encoding="utf-8")))
classes = sorted({r["class"] for r in rows})
val = [r for r in rows if r["split"] == "val"]
core_train = [r for r in rows if r["split"] == "train" and r["source"] == "alistairking"
              and r["domain"] in ("default", "real_world")]
sets = {"train": random.Random(42).sample(core_train, len(val)), "val": val}
arrays = {k: (torch.from_numpy(np.stack([load(r["path"]) for r in v])).permute(0, 3, 1, 2),
              torch.tensor([classes.index(r["class"]) for r in v])) for k, v in sets.items()}
device = torch.device("cuda")


@torch.inference_mode()
def loss_of(model, name, mean, std):
    images, targets = arrays[name]
    total, correct = 0.0, 0
    for i in range(0, len(targets), BATCH):
        x = (images[i:i + BATCH].to(device).float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        y = targets[i:i + BATCH].to(device)
        total += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    return total / len(targets), correct / len(targets)


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
records = []
for path in map(Path, sys.argv[2:]):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    mean = torch.tensor(ckpt["mean"], device=device)[:, None, None]
    std = torch.tensor(ckpt["std"], device=device)[:, None, None]
    weights = [p for p in model.parameters() if p.ndim > 1]
    origin = [p.detach().clone() for p in weights]
    for direction in range(DIRECTIONS):
        generator = torch.Generator().manual_seed(1000 + direction)
        steps = []
        for w in origin:
            d = torch.randn(w.shape, generator=generator).to(device)
            shape = (-1,) + (1,) * (w.ndim - 1)          # chuẩn theo từng filter
            scale = w.flatten(1).norm(dim=1) / (d.flatten(1).norm(dim=1) + 1e-10)
            steps.append(d * scale.view(shape))
        for alpha in ALPHAS:
            with torch.no_grad():
                for p, w, d in zip(weights, origin, steps):
                    p.copy_(w + alpha * d)
            for name in arrays:
                loss, accuracy = loss_of(model, name, mean, std)
                records.append(dict(checkpoint=path.stem, direction=direction, alpha=alpha, split=name,
                                    loss=loss, accuracy=accuracy))
        print(path.stem, "hướng", direction, "xong", flush=True)

with open(out / "flatness.csv", "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

names = list(dict.fromkeys(r["checkpoint"] for r in records))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
print(f"\n{'checkpoint':<18}{'split':<7}" + "".join(f"{f'α=±{a}':>10}" for a in (0, 0.1, 0.25, 0.5, 1.0)))
for ax, split in zip(axes, arrays):
    for name in names:
        curve = [np.mean([r["loss"] for r in records
                          if r["checkpoint"] == name and r["split"] == split and r["alpha"] == a]) for a in ALPHAS]
        ax.plot(ALPHAS, curve, marker="o", ms=3, label=name)
        at = dict(zip(ALPHAS, curve))
        print(f"{name:<18}{split:<7}" + "".join(f"{(at[a] + at[-a]) / 2:>10.3f}" for a in (0.0, 0.1, 0.25, 0.5, 1.0)))
    ax.axhline(np.log(NUM_CLASSES), color="gray", ls=":", lw=1)
    ax.set(title=f"Loss quanh nghiệm · {split}", xlabel="α (độ lớn nhiễu)", ylabel="cross-entropy")
    ax.legend()
fig.tight_layout()
fig.savefig(out / "flatness.png", dpi=140)
