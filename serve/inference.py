"""Inference for the chosen SE-ResNeXt-50-D (15 labels), with the same preprocessing as training/evaluation.

Training/eval preprocessing (training/waste30-clean-resnet.ipynb, data-loading and transform cells):
  1. open, convert to RGB;
  2. if not 256x256: scale so the shorter side is 256 (bicubic, keep aspect ratio), then centre-crop 256x256;
  3. evaluation: CenterCrop(224) -> uint8 to float / 255 -> Normalize(mean, std) (stored in the checkpoint).
Only addition for photos: EXIF orientation is applied (the dataset images are already upright).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from arch import create_model  # noqa: E402

NATIVE_SIZE = 256


def load_config(path: str | Path = ROOT / "serve" / "config.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def to_native(image: Image.Image, exif: bool = True) -> Image.Image:
    """Same steps as the `load` function of the training notebook (plus optional EXIF rotation for photos)."""
    if exif:
        image = ImageOps.exif_transpose(image)
    rgb = image.convert("RGB")
    if rgb.size != (NATIVE_SIZE, NATIVE_SIZE):
        scale = NATIVE_SIZE / min(rgb.size)
        w, h = max(NATIVE_SIZE, round(rgb.width * scale)), max(NATIVE_SIZE, round(rgb.height * scale))
        rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
        left, top = (w - NATIVE_SIZE) // 2, (h - NATIVE_SIZE) // 2
        rgb = rgb.crop((left, top, left + NATIVE_SIZE, top + NATIVE_SIZE))
    return rgb


class Classifier:
    def __init__(self, config: dict | None = None, device: str = "cpu"):
        self.config = config or load_config()
        self.device = torch.device(device)
        self.models, self.meta = [], []
        for rel in self.config["checkpoints"]:
            path = Path(rel) if Path(rel).is_absolute() else ROOT / rel
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = create_model(self.config["model"], self.config["num_classes"], tuple(self.config["arch"]))
            model.load_state_dict(ck["state_dict"], strict=True)
            self.models.append(model.eval().to(self.device))
            self.meta.append({k: ck[k] for k in ("classes", "mean", "std", "crop_size", "split_fingerprint", "val_macro_f1", "epoch")})
        first = self.meta[0]
        assert all(m["classes"] == first["classes"] and m["mean"] == first["mean"] for m in self.meta)
        self.classes = list(first["classes"])
        self.transform = T.Compose([
            T.CenterCrop(first["crop_size"]),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(first["mean"], first["std"]),
        ])
        self.names_vi = {}
        vi = ROOT / self.config["labels_vi"]
        if vi.exists():
            with vi.open(encoding="utf-8-sig") as stream:
                self.names_vi = {r["label15"]: r["ten_tieng_viet"] for r in csv.DictReader(stream)}

    def preprocess(self, image: Image.Image, exif: bool = True) -> torch.Tensor:
        native = to_native(image, exif=exif)
        tensor = torch.from_numpy(np.asarray(native).copy()).permute(2, 0, 1)  # uint8, CHW
        return self.transform(tensor)

    @torch.inference_mode()
    def probabilities(self, batch: torch.Tensor) -> torch.Tensor:
        batch = batch.to(self.device)
        return torch.stack([m(batch).softmax(1) for m in self.models]).mean(0).cpu()

    def predict(self, image: Image.Image, top_k: int | None = None) -> dict:
        probs = self.probabilities(self.preprocess(image).unsqueeze(0))[0]
        k = top_k or self.config["top_k"]
        values, indices = probs.topk(k)
        top = [dict(label=self.classes[i], name_vi=self.names_vi.get(self.classes[i], self.classes[i]), probability=float(v))
               for v, i in zip(values, indices)]
        threshold = self.config.get("min_confidence", 0.0)
        return dict(top=top, confident=top[0]["probability"] >= threshold, min_confidence=threshold)
