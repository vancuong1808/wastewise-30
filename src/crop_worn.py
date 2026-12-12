"""Crop the garment out of 'worn' clothing photos (person wearing clothes).

Uses a human-parsing SegFormer (mattmdjaga/segformer_b2_clothes) to find garment
pixels (upper clothes, dress, coat, skirt, pants, scarf, belt, bag), drops head/face/
hair/skin, and crops the garment box with a small margin. Faces are excluded by
starting the crop below the lowest face/hair pixel when they overlap.

Output: E:/wastewise-30/data/worn_crops/<id>.png (256 short side) + crops.csv.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

os.environ.setdefault("HF_HOME", "E:/cnntention-data/hf-cache")
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation  # noqa: E402

RAW = Path("E:/wastewise-30/data/raw/images/images")
REPO = Path(__file__).resolve().parents[1]
MODEL = "mattmdjaga/segformer_b2_clothes"
# Labels of this model: 0 bg, 1 hat, 2 hair, 3 sunglasses, 4 upper-clothes, 5 skirt, 6 pants,
# 7 dress, 8 belt, 9 left-shoe, 10 right-shoe, 11 face, 12 left-leg, 13 right-leg,
# 14 left-arm, 15 right-arm, 16 bag, 17 scarf
GARMENT = [4, 5, 6, 7, 8, 17]
HEAD = [1, 2, 3, 11]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("E:/wastewise-30/data/worn_crops"))
    parser.add_argument("--margin", type=float, default=0.06)
    parser.add_argument("--min-area", type=float, default=0.06, help="min garment share of the image")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(REPO / "decisions/restore_trainonly.csv")
    rows = rows[rows.domain == "worn"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).to(device).eval()

    results = []
    for r in rows.itertuples():
        image = Image.open(RAW / r.path).convert("RGB")
        w, h = image.size
        with torch.inference_mode():
            logits = model(**processor(images=image, return_tensors="pt").to(device)).logits
            seg = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear").argmax(1)[0].cpu().numpy()
        garment = np.isin(seg, GARMENT)
        share = garment.mean()
        status = "ok"
        if share < args.min_area:
            status = "too_small"
        ys, xs = np.nonzero(garment)
        if len(ys) == 0:
            results.append(dict(id=r.id, status="no_garment", share=0.0))
            continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        head = np.isin(seg, HEAD)
        if head.any():
            hy = np.nonzero(head)[0].max()           # lowest head pixel
            if hy > y0 and hy < y1:
                y0 = hy + 1                          # start below the face
        my, mx = int((y1 - y0) * args.margin), int((x1 - x0) * args.margin)
        box = (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx + 1), min(h, y1 + my + 1))
        crop = image.crop(box)
        # pad to square with edge colour so the garment is not cut again by the 256 centre-crop
        side = max(crop.size)
        canvas = Image.new("RGB", (side, side), tuple(int(v) for v in np.asarray(crop).reshape(-1, 3).mean(0)))
        canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        canvas = canvas.resize((256, 256), Image.Resampling.BICUBIC)
        canvas.save(args.out / f"{r.id}.png")
        results.append(dict(id=r.id, status=status, share=round(float(share), 3),
                            box="%d,%d,%d,%d" % box, crop_px=f"{crop.width}x{crop.height}"))
    out = pd.DataFrame(results)
    out.to_csv(args.out / "crops.csv", index=False)
    print(out.status.value_counts().to_string())


if __name__ == "__main__":
    main()
