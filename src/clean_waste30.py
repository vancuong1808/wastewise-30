"""Data-cleaning pipeline for the 30-class Recyclable and Household Waste dataset (alistairking).

Produces a manifest (one row per raw image) with metadata, quality flags, duplicate groups,
label-issue scores and a final keep/drop/relabel decision. Splitting is NOT done here: the
training pipeline splits the kept rows by ``group_id``.

Stages (each caches its output in --out, rerun with --force to recompute):
  scan     decode every image; metadata, pixel hash, quality stats, 64x64 gray thumbnails
  embed    CLIP image embeddings (+ horizontally flipped), zero-shot text embeddings
  dups     exact duplicates (pixel hash) + near duplicates (CLIP cosine candidates verified by
           64x64 normalised pixel correlation, flip included) -> union-find group_id
  labels   out-of-fold logistic-regression probabilities on CLIP features (group k-fold) +
           zero-shot probabilities -> confident-learning label issues
  content  zero-shot content checks: illustration/render, target absent/unrecognisable
  sheets   contact sheets of every flagged image for visual review + review.csv template
  finalize merge review decisions (review.csv) into manifest.csv + summary.json

Usage:
  python src/clean_waste30.py --raw E:/wastewise-30/data/raw/images/images \
      --out E:/wastewise-30/data/clean --stage all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

DOMAINS = ("default", "real_world")
CLIP_MODEL = ("ViT-L-14", "datacomp_xl_s13b_b90k")
NEAR_DUP_COS = 0.93  # CLIP cosine to become a near-dup candidate
NEAR_DUP_CORR = 0.97  # 64x64 gray normalised correlation to confirm it
NEAR_DUP_PIX_COS = 0.80  # relaxed CLIP gate when 64x64 pixel corr is near-identical
NEAR_DUP_PIX_CORR = 0.985
NEAR_DUP_CROP_COS = 0.965  # high CLIP cosine for cropped/watermarked copies
NEAR_DUP_CROP_CORR = 0.85  # shifted 44x44 center-crop correlation to confirm it
CLASS_TEXT = {  # readable names for zero-shot prompts; default: folder name with spaces
    "aerosol_cans": "aerosol spray can",
    "aluminum_food_cans": "aluminum food can",
    "aluminum_soda_cans": "aluminum soda can",
    "cardboard_boxes": "cardboard box",
    "cardboard_packaging": "cardboard packaging",
    "clothing": "piece of clothing",
    "coffee_grounds": "pile of used coffee grounds",
    "disposable_plastic_cutlery": "disposable plastic fork, knife or spoon",
    "eggshells": "broken eggshells",
    "food_waste": "food waste",
    "glass_beverage_bottles": "glass beverage bottle",
    "glass_cosmetic_containers": "glass cosmetic jar or bottle",
    "glass_food_jars": "glass food jar",
    "magazines": "magazine",
    "newspaper": "newspaper",
    "office_paper": "sheet of office paper",
    "paper_cups": "paper cup",
    "plastic_cup_lids": "plastic cup lid",
    "plastic_detergent_bottles": "plastic detergent bottle",
    "plastic_food_containers": "plastic food container",
    "plastic_shopping_bags": "plastic shopping bag",
    "plastic_soda_bottles": "plastic soda bottle",
    "plastic_straws": "plastic drinking straw",
    "plastic_trash_bags": "plastic trash bag",
    "plastic_water_bottles": "plastic water bottle",
    "shoes": "shoe",
    "steel_food_cans": "steel food can",
    "styrofoam_cups": "styrofoam cup",
    "styrofoam_food_containers": "styrofoam food container",
    "tea_bags": "used tea bag",
}
TEMPLATES = (
    "a photo of a {}.",
    "a photo of a {}, household waste.",
    "a close-up photo of a {}.",
    "a photo of a used {} in the trash.",
)
CONTENT_PROMPTS = {
    "photo": ["a real photograph of an object.", "a photo taken with a camera."],
    "illustration": [
        "a cartoon illustration.",
        "clip art.",
        "a 3D render of an object.",
        "a vector graphic icon.",
        "a product catalog image with text.",
        "a screenshot with text.",
    ],
    "absent": [
        "an empty background with nothing on it.",
        "a blurry unrecognizable image.",
        "a photo of a messy scene with no clear object.",
    ],
}


# --------------------------------------------------------------------------- helpers
def save_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def norm_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32) - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


# --------------------------------------------------------------------------- scan
def scan_one(args: tuple[int, Path, Path]) -> tuple[dict, np.ndarray]:
    idx, root, path = args
    rel = path.relative_to(root).as_posix()
    label, domain = rel.split("/")[:2]
    row: dict = {"id": idx, "path": rel, "label": label, "domain": domain}
    raw = path.read_bytes()
    row["file_bytes"] = len(raw)
    row["file_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(path) as im:
            row.update(format=im.format, mode=im.mode, width=im.width, height=im.height)
            rgb = im.convert("RGB")
    except Exception as e:  # unreadable/corrupt
        row.update(readable=0, error=str(e)[:120])
        return row, np.zeros((64, 64), np.uint8)
    a = np.asarray(rgb)
    row["readable"] = 1
    row["pixel_sha256"] = hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()
    g = np.asarray(rgb.convert("L"), dtype=np.float32)
    row["mean_r"], row["mean_g"], row["mean_b"] = (
        round(float(v), 1) for v in a.reshape(-1, 3).mean(0)
    )
    row["brightness"] = round(float(g.mean()), 1)
    row["contrast"] = round(float(g.std()), 1)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    row["sharpness"] = round(float(lap.var()), 1)  # Laplacian variance; low = blurry
    border = np.concatenate(
        [
            a[:4].reshape(-1, 3),
            a[-4:].reshape(-1, 3),
            a[:, :4].reshape(-1, 3),
            a[:, -4:].reshape(-1, 3),
        ]
    )
    row["white_border"] = round(float((border.min(1) > 235).mean()), 3)  # studio background share
    thumb = np.asarray(rgb.convert("L").resize((64, 64), Image.Resampling.BILINEAR), np.uint8)
    return row, thumb


def stage_scan(raw: Path, out: Path) -> None:
    files = sorted(
        p
        for p in raw.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    )
    print(f"scan: {len(files)} files under {raw}")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(scan_one, [(i, raw, p) for i, p in enumerate(files)], chunksize=64))
    rows = [r for r, _ in res]
    np.save(out / "thumbs64.npy", np.stack([t for _, t in res]))
    fields = [
        "id",
        "path",
        "label",
        "domain",
        "readable",
        "error",
        "format",
        "mode",
        "width",
        "height",
        "file_bytes",
        "file_sha256",
        "pixel_sha256",
        "mean_r",
        "mean_g",
        "mean_b",
        "brightness",
        "contrast",
        "sharpness",
        "white_border",
    ]
    save_csv(out / "scan.csv", rows, fields)
    print(
        "labels:", len({r["label"] for r in rows}), "| domains:", Counter(r["domain"] for r in rows)
    )
    print(
        "unreadable:",
        sum(r["readable"] != 1 for r in rows),
        "| formats:",
        Counter(r.get("format") for r in rows),
        "| sizes:",
        Counter((r.get("width"), r.get("height")) for r in rows).most_common(3),
    )


# --------------------------------------------------------------------------- embed
def load_clip():
    """CLIP in fp16 on the GPU (fp32 on CPU). Low-RAM path: materialising the 1.7 GB fp32
    checkpoint in host RAM (plain or mmap) crashes with an access violation on this machine, so the
    weights go straight to the GPU, are cast tensor by tensor, and only then is the model built."""
    import open_clip
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    ckpt = open_clip.download_pretrained(open_clip.get_pretrained_cfg(*CLIP_MODEL))
    sd = torch.load(ckpt, map_location=dev, weights_only=True)
    for k in list(sd):
        sd[k] = sd[k].to(dtype)
    if dev == "cuda":
        torch.cuda.empty_cache()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    with torch.device(dev):
        model, _, prep = open_clip.create_model_and_transforms(CLIP_MODEL[0], device=dev)
    torch.set_default_dtype(prev)
    model.load_state_dict(sd)
    del sd
    if dev == "cuda":
        torch.cuda.empty_cache()
    return model.eval(), prep, dev, dtype


def stage_embed(raw: Path, out: Path, batch: int) -> None:
    import open_clip
    import torch

    rows = load_csv(out / "scan.csv")
    model, prep, dev, dtype = load_clip()
    tok = open_clip.get_tokenizer(CLIP_MODEL[0])

    def load(r: dict) -> tuple:
        im = Image.open(raw / r["path"]).convert("RGB")
        return prep(im), prep(ImageOps.mirror(im))

    feats, feats_flip = [], []
    with torch.no_grad(), ThreadPoolExecutor(8) as ex:
        for s in range(0, len(rows), batch):
            pairs = list(ex.map(load, rows[s : s + batch]))
            x = torch.stack([p[0] for p in pairs] + [p[1] for p in pairs]).to(dev, dtype)
            f = model.encode_image(x).float()
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
            n = len(pairs)
            feats.append(f[:n]), feats_flip.append(f[n:])
            if s // batch % 20 == 0:
                print(f"embed {s + n}/{len(rows)}", flush=True)
        classes = sorted({r["label"] for r in rows})

        def text(prompts: list[str]) -> np.ndarray:
            t = model.encode_text(tok(prompts).to(dev)).float()
            t = torch.nn.functional.normalize(t, dim=-1).mean(0)
            return torch.nn.functional.normalize(t, dim=0).cpu().numpy()

        cls_text = np.stack(
            [
                text([t.format(CLASS_TEXT.get(c, c.replace("_", " "))) for t in TEMPLATES])
                for c in classes
            ]
        )
        content_text = np.stack([text(v) for v in CONTENT_PROMPTS.values()])
    np.save(out / "clip_img.npy", np.concatenate(feats).astype(np.float16))
    np.save(out / "clip_img_flip.npy", np.concatenate(feats_flip).astype(np.float16))
    np.savez(
        out / "clip_text.npz",
        classes=np.array(classes),
        cls=cls_text,
        content=content_text,
        content_names=np.array(list(CONTENT_PROMPTS)),
        logit_scale=float(model.logit_scale.exp()),
    )
    print("embed done:", len(rows), "images, model", CLIP_MODEL)


# --------------------------------------------------------------------------- dups
def shift_center_corr(ta: np.ndarray, tb: np.ndarray) -> float:
    """Max normalised correlation of center 44x44 crop of ta over +-6px shifts (and flip) of tb."""
    a = ta[10:54, 10:54].astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    best = -1.0
    for b_src in (tb, tb[:, ::-1]):
        for dy in (-6, -3, 0, 3, 6):
            for dx in (-6, -3, 0, 3, 6):
                b = b_src[10 + dy : 54 + dy, 10 + dx : 54 + dx].astype(np.float32)
                b = (b - b.mean()) / (b.std() + 1e-6)
                c = float((a * b).mean())
                if c > best:
                    best = c
    return best


def stage_dups(out: Path) -> None:
    rows = load_csv(out / "scan.csv")
    n = len(rows)
    f = np.load(out / "clip_img.npy").astype(np.float32)
    ff = np.load(out / "clip_img_flip.npy").astype(np.float32)
    thumbs2d = np.load(out / "thumbs64.npy")
    thumbs = thumbs2d.reshape(n, -1)
    z = norm_rows(thumbs)
    zf = norm_rows(thumbs2d[:, :, ::-1].reshape(n, -1))
    uf = UnionFind(n)
    pairs = []
    # exact pixel duplicates
    by_hash = defaultdict(list)
    for r in rows:
        if r["readable"] == "1":
            by_hash[r["pixel_sha256"]].append(int(r["id"]))
    for ids in by_hash.values():
        for j in ids[1:]:
            uf.union(ids[0], j)
            pairs.append((ids[0], j, "exact", 1.0, 1.0))
    # Pass 1: CLIP cos >= 0.93 + 64x64 pixel corr >= 0.97
    # Pass 2a: relaxed CLIP cos >= 0.80 + very high pixel corr >= 0.985 (watermarked/recompressed)
    # Pass 2b: high CLIP cos >= 0.965 + shifted 44x44 center-crop corr >= 0.85 (cropped/aspect-shifted)
    cand = 0
    for s in range(0, n, 2048):
        sim = np.maximum(f[s : s + 2048] @ f.T, f[s : s + 2048] @ ff.T)
        ii, jj = np.nonzero(sim >= NEAR_DUP_PIX_COS)
        for i, j in zip(ii + s, jj, strict=True):
            i, j = int(i), int(j)
            if j <= i:
                continue
            cos = float(sim[i - s, j])
            c, cf = float(z[i] @ z[j]), float(z[i] @ zf[j])
            pc = max(c, cf)
            if cos >= NEAR_DUP_COS and pc >= NEAR_DUP_CORR:
                cand += 1
                uf.union(i, j)
                pairs.append((i, j, "flip" if cf > c else "near", round(pc, 4), round(cos, 4)))
            elif pc >= NEAR_DUP_PIX_CORR:
                cand += 1
                uf.union(i, j)
                pairs.append((i, j, "near_pix", round(pc, 4), round(cos, 4)))
            elif cos >= NEAR_DUP_CROP_COS and uf.find(i) != uf.find(j):
                sc = shift_center_corr(thumbs2d[i], thumbs2d[j])
                if sc >= NEAR_DUP_CROP_CORR:
                    cand += 1
                    uf.union(i, j)
                    pairs.append((i, j, "near_crop", round(sc, 4), round(cos, 4)))
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    out_rows = []
    for root, ids in groups.items():
        labels = {rows[i]["label"] for i in ids}
        for i in ids:
            out_rows.append(
                {
                    "id": i,
                    "group_id": f"g{root:05d}",
                    "group_size": len(ids),
                    "group_labels": "|".join(sorted(labels)),
                    "group_conflict": int(len(labels) > 1),
                    "group_rep": int(i == min(ids)),
                }
            )
    out_rows.sort(key=lambda r: r["id"])
    save_csv(out / "dups.csv", out_rows)
    save_csv(
        out / "dup_pairs.csv",
        [dict(zip(("a", "b", "kind", "pixel_corr", "clip_cos"), p, strict=True)) for p in pairs],
    )
    sizes = Counter(len(v) for v in groups.values())
    print(
        f"dups: {cand} CLIP candidates -> {len(pairs)} verified pairs ({Counter(p[2] for p in pairs)})"
    )
    print(
        "group sizes:",
        dict(sorted(sizes.items())),
        "| conflicting-label groups:",
        sum(len({rows[i]["label"] for i in v}) > 1 for v in groups.values()),
    )


# --------------------------------------------------------------------------- labels
def stage_labels(out: Path, folds: int) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    rows = load_csv(out / "scan.csv")
    dups = load_csv(out / "dups.csv")
    t = np.load(out / "clip_text.npz")
    classes = list(t["classes"])
    y = np.array([classes.index(r["label"]) for r in rows])
    groups = np.array([d["group_id"] for d in dups])
    x = np.load(out / "clip_img.npy").astype(np.float32)
    # out-of-fold probabilities: the model never saw the image (or its duplicates) it scores
    oof = np.zeros((len(y), len(classes)), np.float32)
    for k, (tr, te) in enumerate(
        StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(x, y, groups)
    ):
        clf = LogisticRegression(C=2.0, max_iter=2000)
        clf.fit(x[tr], y[tr])
        oof[te] = clf.predict_proba(x[te])
        print(f"fold {k}: acc {(oof[te].argmax(1) == y[te]).mean():.4f}", flush=True)
    zs_logits = float(t["logit_scale"]) * x @ t["cls"].T
    zs = np.exp(zs_logits - zs_logits.max(1, keepdims=True))
    zs /= zs.sum(1, keepdims=True)
    # confident learning (Northcutt et al. 2021): per-class threshold = mean self-confidence
    thr = np.array([oof[y == k, k].mean() for k in range(len(classes))])
    above = oof >= thr[None]
    cl_pred = np.where(above.any(1), np.where(above, oof, -1).argmax(1), y)
    issue = (cl_pred != y) & (oof[np.arange(len(y)), cl_pred] > oof[np.arange(len(y)), y])
    print(
        f"OOF acc {(oof.argmax(1) == y).mean():.4f} | zero-shot acc {(zs.argmax(1) == y).mean():.4f}"
    )
    out_rows = []
    for i in range(len(y)):
        top = oof[i].argsort()[::-1][:2]
        out_rows.append(
            {
                "id": i,
                "p_given": round(float(oof[i, y[i]]), 4),
                "pred": classes[top[0]],
                "p_pred": round(float(oof[i, top[0]]), 4),
                "second": classes[top[1]],
                "p_second": round(float(oof[i, top[1]]), 4),
                "cl_issue": int(issue[i]),
                "cl_suggest": classes[cl_pred[i]],
                "zs_pred": classes[zs[i].argmax()],
                "zs_p_given": round(float(zs[i, y[i]]), 4),
                "zs_p_pred": round(float(zs[i].max()), 4),
            }
        )
    save_csv(out / "labels.csv", out_rows)
    np.save(out / "oof_probs.npy", oof)
    both = sum(r["cl_issue"] and r["zs_pred"] == r["cl_suggest"] for r in out_rows)
    print(
        f"confident-learning issues: {int(issue.sum())} | of which zero-shot agrees on new label: {both}"
    )
    print(
        "issues per class:",
        Counter(r["label"] for r, i in zip(rows, issue, strict=True) if i).most_common(10),
    )


# --------------------------------------------------------------------------- content
def stage_content(out: Path) -> None:
    rows = load_csv(out / "scan.csv")
    t = np.load(out / "clip_text.npz")
    classes = list(t["classes"])
    x = np.load(out / "clip_img.npy").astype(np.float32)
    names = list(t["content_names"])
    y = np.array([classes.index(r["label"]) for r in rows])
    # photo vs illustration
    s = float(t["logit_scale"]) * x @ t["content"].T
    pi, pp = names.index("illustration"), names.index("photo")
    p_illu = 1 / (1 + np.exp(-(s[:, pi] - s[:, pp])))
    # given class vs "absent/unrecognisable"
    pa = names.index("absent")
    cls_s = float(t["logit_scale"]) * (x * t["cls"][y]).sum(1)
    p_absent = 1 / (1 + np.exp(-(s[:, pa] - cls_s)))
    # off-topic: the given class (as a real object) vs distractor scenes that share its topic words
    p_off, p_off_ext, p_off_cloth = offtopic_scores(out, x, y)
    out_rows = [
        {
            "id": i,
            "p_illustration": round(float(p_illu[i]), 4),
            "p_absent": round(float(p_absent[i]), 4),
            "p_offtopic": round(float(p_off[i]), 4),
            "p_offtopic_ext": round(float(p_off_ext[i]), 4),
            "p_offtopic_clothing": round(float(p_off_cloth[i]), 4),
        }
        for i in range(len(rows))
    ]
    save_csv(out / "content.csv", out_rows)
    for k, v in (("illustration", p_illu), ("absent", p_absent)):
        print(
            k,
            "quantiles 50/90/99/99.9:",
            np.round(np.quantile(v, [0.5, 0.9, 0.99, 0.999]), 3),
            "| >0.5:",
            int((v > 0.5).sum()),
        )
    print(
        "offtopic quantiles 50/90/99:",
        np.round(np.quantile(p_off, [0.5, 0.9, 0.99]), 3),
        "| >0.5:",
        int((p_off > 0.5).sum()),
    )


DISTRACTORS = (
    "an infographic with charts and text.",
    "a map.",
    "a screenshot of a website.",
    "a TV news screenshot.",
    "a poster or flyer with large text.",
    "a diagram.",
    "a car or truck.",
    "a building or architecture.",
    "a giant sculpture or art installation.",
    "a portrait of a person.",
    "a group of people.",
    "an office interior.",
    "a shop interior.",
    "a landscape.",
    "a stack of compressed bales at a recycling plant.",
)
# Second list, added after reviewing what the first one missed. Visual check: ~40% of what it alone
# removes is valid (plain cans, paper reams, glass jars), so it only flags ("offtopic_weak").
DISTRACTORS_EXT = (
    "an aluminum foil food tray.",
    "a stainless steel food container or pan.",
    "metal kitchen storage canisters.",
    "office desk accessories like letter trays, binder clips and staplers.",
    "a text document or report page.",
    "dinosaurs or animals.",
)


DISTRACTORS_CLOTHING = (
    "a fashion model wearing an outfit.",
    "a full-body portrait of a person modelling clothes.",
)


def offtopic_scores(
    out: Path, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P(distractor) in a softmax over [given class, distractors], for base, extended and clothing."""
    cache = out / "distractor_text.npy"
    if not cache.exists():
        import open_clip
        import torch

        model, _, dev, _ = load_clip()
        tok = open_clip.get_tokenizer(CLIP_MODEL[0])
        with torch.no_grad():
            t = torch.nn.functional.normalize(
                model.encode_text(tok(list(DISTRACTORS + DISTRACTORS_EXT)).to(dev)).float(), dim=-1
            )
        np.save(cache, t.cpu().numpy())
    d = np.load(cache)
    cloth_cache = out / "distractor_clothing_text.npy"
    if not cloth_cache.exists():
        import open_clip
        import torch

        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 2.5e9:
            model, _, dev, _ = load_clip()
            tok = open_clip.get_tokenizer(CLIP_MODEL[0])
            with torch.no_grad():
                tc = torch.nn.functional.normalize(
                    model.encode_text(tok(list(DISTRACTORS_CLOTHING)).to(dev)).float(), dim=-1
                )
            np.save(cloth_cache, tc.cpu().numpy())
            del model
            torch.cuda.empty_cache()
        else:
            raise RuntimeError("Need >= 2.5 GB free GPU VRAM to compute distractor_clothing_text.npy")
    dc = np.load(cloth_cache)
    t = np.load(out / "clip_text.npz")
    scale = float(t["logit_scale"])
    own = scale * (x * t["cls"][y]).sum(1, keepdims=True)

    def p_off(dd: np.ndarray) -> np.ndarray:
        logits = np.concatenate([own, scale * x @ dd.T], 1)
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return 1 - p[:, 0] / p.sum(1)

    d_base = d[: len(DISTRACTORS)]
    return p_off(d_base), p_off(d), p_off(np.concatenate([d_base, dc], axis=0))


# --------------------------------------------------------------------------- decision rules
# Thresholds were set by looking at contact sheets of each score band (see docs/waste30-cleaning.md).
ABSENT_DROP = 0.30  # p_absent >= this: the labelled object is not in the image (people, offices, placeholders)
ABSENT_SOFT = 0.10  # p_absent >= this AND the label model disagrees (p_given < 0.5): also dropped
ILLU_DROP = 0.9999  # clip art, infographics, templates
ILLU_FLAG = (
    0.999  # mostly renders/mock-ups/magazine covers: kept, flagged "digital" for an ablation
)
OFFTOPIC_DROP = (
    0.5  # stores, offices, people modelling outfits, templates, charts, vehicles (~80-100% bad)
)
OFFTOPIC_FLAG = 0.2  # mixed (real front pages vs infographics): kept, flagged "offtopic_weak"
OFFTOPIC_CLOTHING_DROP = 0.90  # fashion-model / full-body portrait threshold for clothing (~90% precision)
# Class pairs that the source itself mixes (identical images filed under both classes). CLIP disagreement
# inside these pairs is not evidence of a wrong label, so we never relabel across them.
AMBIGUOUS_PAIRS = (
    {"aluminum_food_cans", "steel_food_cans"},
    {"cardboard_boxes", "cardboard_packaging"},
)
MERGE_28 = {
    "aluminum_food_cans": "metal_food_cans",
    "steel_food_cans": "metal_food_cans",
    "cardboard_boxes": "cardboard",
    "cardboard_packaging": "cardboard",
}
# Classes where people wearing the item is the intended content: no soft-absent rule.
PEOPLE_OK = {"shoes"}


def merged(out: Path) -> list[dict]:
    base = load_csv(out / "scan.csv")
    for name in ("dups", "labels", "content"):
        p = out / f"{name}.csv"
        if p.exists():
            for r, e in zip(base, load_csv(p), strict=True):
                assert r["id"] == e["id"]
                r.update(e)
    return base


def is_ambiguous(a: str, b: str) -> bool:
    return {a, b} in AMBIGUOUS_PAIRS


def flags_for(r: dict) -> list[str]:
    f = []
    if r["readable"] != "1":
        return ["unreadable"]
    if int(r["width"]) < 64 or int(r["height"]) < 64:
        f.append("tiny")
    if r.get("group_conflict") == "1":
        f.append("dup_conflict")
    if r.get("cl_issue") == "1":
        f.append("ambiguous_pair" if is_ambiguous(r["label"], r["cl_suggest"]) else "label_issue")
    pa, pi = float(r.get("p_absent", 0)), float(r.get("p_illustration", 0))
    if pa >= ABSENT_DROP or (
        pa >= ABSENT_SOFT and float(r["p_given"]) < 0.5 and r["label"] not in PEOPLE_OK
    ):
        f.append("absent")
    po = float(r.get("p_offtopic", 0))
    poc = float(r.get("p_offtopic_clothing", 0)) if r["label"] == "clothing" else 0.0
    if po >= OFFTOPIC_DROP or poc >= OFFTOPIC_CLOTHING_DROP:
        f.append("offtopic")
    elif po >= OFFTOPIC_FLAG or float(r.get("p_offtopic_ext", 0)) >= OFFTOPIC_DROP:
        f.append("offtopic_weak")
    if pi >= ILLU_DROP:
        f.append("illustration")
    elif pi >= ILLU_FLAG:
        f.append("digital")
    return f


def contact_sheet(raw: Path, rows: list[dict], path: Path, note) -> None:
    cell, cols = 192, 6
    sheet = Image.new("RGB", (cols * cell, math.ceil(len(rows) / cols) * (cell + 30)), "white")
    d = ImageDraw.Draw(sheet)
    for k, r in enumerate(rows):
        x0, y0 = (k % cols) * cell, (k // cols) * (cell + 30)
        im = Image.open(raw / r["path"]).convert("RGB")
        im.thumbnail((cell - 4, cell - 4))
        sheet.paste(im, (x0 + 2, y0 + 2))
        d.text((x0 + 3, y0 + cell - 1), f"#{r['id']} {r['label'][:24]}", fill="black")
        d.text((x0 + 3, y0 + cell + 12), note(r)[:30], fill="red")
    sheet.save(path, quality=88)


def stage_sheets(raw: Path, out: Path) -> None:
    """Contact sheets of label issues that still need a human decision (not yet in review.csv)."""
    rows = merged(out)
    reviewed = (
        {r["id"] for r in load_csv(out / "review.csv")} if (out / "review.csv").exists() else set()
    )
    todo = [
        r
        for r in rows
        if "label_issue" in flags_for(r)
        and r.get("group_conflict") != "1"
        and r["id"] not in reviewed
    ]
    sheet_dir = out / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    for k in range(0, len(todo), 36):
        contact_sheet(
            raw,
            todo[k : k + 36],
            sheet_dir / f"label_issue_{k // 36:02d}.jpg",
            lambda r: f"->{r['cl_suggest']} {float(r['p_pred']):.2f}",
        )
    print(f"label issues awaiting review: {len(todo)} -> {sheet_dir}")


def compute_scene_stats(raw: Path, out: Path, rows: list[dict]) -> dict[str, tuple[float, int]]:
    """Uniform-backdrop stats (cached in scene_stats.csv) catching white, black, grey and coloured studios."""
    cache = out / "scene_stats.csv"
    if cache.exists():
        cached = load_csv(cache)
        if len(cached) == len(rows):
            return {r["id"]: (float(r["border_unif"]), int(r["corner_match"])) for r in cached}

    def one(r: dict) -> dict:
        if r.get("readable") != "1":
            return {"id": r["id"], "border_unif": 0.0, "corner_match": 0}
        a = np.asarray(Image.open(raw / r["path"]).convert("RGB"), dtype=np.float32)
        b = np.concatenate(
            [a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)],
            axis=0,
        )
        med = np.median(b, axis=0)
        unif = round(float((np.abs(b - med).max(axis=1) <= 18).mean()), 3)
        c_meds = np.array(
            [
                np.median(a[:8, :8].reshape(-1, 3), axis=0),
                np.median(a[:8, -8:].reshape(-1, 3), axis=0),
                np.median(a[-8:, :8].reshape(-1, 3), axis=0),
                np.median(a[-8:, -8:].reshape(-1, 3), axis=0),
            ]
        )
        c_match = int((np.abs(c_meds - med).max(axis=1) <= 22).sum())
        return {"id": r["id"], "border_unif": unif, "corner_match": c_match}

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, rows, chunksize=64))
    save_csv(cache, res, ["id", "border_unif", "corner_match"])
    return {str(r["id"]): (float(r["border_unif"]), int(r["corner_match"])) for r in res}


def rep_quality_key(r: dict, thumb: np.ndarray) -> tuple:
    """Deterministic image-quality sort key (smaller = better): no border strip, larger effective area,
    higher sharpness, larger file_bytes, deterministic path-hash tie-breaker (no OOF or id bias)."""
    # Detect solid letterbox / watermark strips along top/bottom/left/right 4px edges of 64x64 thumb
    row_std = thumb.astype(np.float32).std(axis=1)
    col_std = thumb.astype(np.float32).std(axis=0)
    has_strip = int(
        row_std[:4].mean() < 1.5
        or row_std[-4:].mean() < 1.5
        or col_std[:4].mean() < 1.5
        or col_std[-4:].mean() < 1.5
    )
    eff_area = float((row_std > 2.5).mean() * (col_std > 2.5).mean())
    sharp = float(r.get("sharpness", 0.0))
    fbytes = int(r.get("file_bytes", 0))
    tie = hashlib.sha256(f"{r['pixel_sha256']}|{r['path']}".encode()).hexdigest()
    return (has_strip, -round(eff_area, 3), -sharp, -fbytes, tie)


def stage_finalize(raw: Path, out: Path) -> None:
    rows = merged(out)
    review = (
        {r["id"]: r for r in load_csv(out / "review.csv")} if (out / "review.csv").exists() else {}
    )
    oof = np.load(out / "oof_probs.npy")
    classes = list(np.load(out / "clip_text.npz")["classes"])
    # A reviewed image stands for its whole duplicate group (members are the same picture): copy the
    # decision to unreviewed members, so a dropped representative is not replaced by its own copy.
    group_of = {r["id"]: r["group_id"] for r in rows}
    by_group = defaultdict(list)
    for rid, rv in review.items():
        by_group[group_of[rid]].append(rv)
    for r in rows:
        if r["id"] not in review and by_group.get(r["group_id"]):
            # prefer a drop if reviewers disagree inside the group
            src = sorted(by_group[r["group_id"]], key=lambda v: v["decision"] != "drop")[0]
            review[r["id"]] = {**src, "reason": src["reason"] + " (group)"}
    for r in rows:
        fl = flags_for(r)
        r["flags"] = "|".join(fl)
        r["final_label"], r["decision"], r["reason"] = r["label"], "keep", ""
        rv = review.get(r["id"])
        if rv:  # human decision wins
            r["decision"], r["reason"] = rv["decision"], rv["reason"]
            if rv["decision"] == "relabel":
                r["final_label"] = rv["new_label"]
        elif "unreadable" in fl or "tiny" in fl:
            r["decision"], r["reason"] = "drop", fl[0]
        elif "absent" in fl:
            r["decision"], r["reason"] = "drop", "target_absent"
        elif "illustration" in fl:
            r["decision"], r["reason"] = "drop", "illustration"
        elif "offtopic" in fl:
            r["decision"], r["reason"] = "drop", "off_topic"
        elif "label_issue" in fl and r.get("group_conflict") != "1":
            r["decision"], r["reason"] = "unreviewed", "label_issue"

    # Same image filed under several classes: resolve once per group.
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    for members in groups.values():
        alive = [r for r in members if r["decision"] in ("keep", "relabel")]
        labels = sorted({r["final_label"] for r in alive})
        if len(labels) <= 1:
            continue
        if any(is_ambiguous(a, b) for a in labels for b in labels if a < b):
            for r in alive:
                r["decision"], r["reason"] = "drop", "conflict_ambiguous_pair"
            continue
        ids = [int(r["id"]) for r in alive]
        score = {c: float(oof[ids, classes.index(c)].mean()) for c in labels}
        best = max(score, key=score.get)
        for r in alive:
            if score[best] < 0.5:
                r["decision"], r["reason"] = "drop", "conflict_unresolved"
            elif r["final_label"] != best:
                r["decision"], r["final_label"], r["reason"] = "relabel", best, "conflict_majority"

    # Keep one image per duplicate group by image quality (no OOF confidence or id tie-break bias).
    thumbs2d = np.load(out / "thumbs64.npy")
    for members in groups.values():
        alive = [r for r in members if r["decision"] in ("keep", "relabel")]
        if len(alive) > 1:
            alive.sort(key=lambda r: rep_quality_key(r, thumbs2d[int(r["id"])]))
            for r in alive[1:]:
                r["decision"], r["reason"] = "drop", "duplicate"

    # Scene type from uniform-backdrop test (catches white, black, grey and coloured studios).
    scene_stats = compute_scene_stats(raw, out, rows)
    for r in rows:
        unif, c_match = scene_stats[str(r["id"])]
        r["border_unif"] = unif
        r["scene"] = (
            "studio"
            if (unif >= 0.55 and c_match >= 2) or float(r["white_border"]) >= 0.60
            else "scene"
        )
        r["final_label_28"] = MERGE_28.get(r["final_label"], r["final_label"])
    fields = [
        "id",
        "path",
        "label",
        "final_label",
        "final_label_28",
        "decision",
        "reason",
        "flags",
        "domain",
        "scene",
        "group_id",
        "group_size",
        "group_conflict",
        "width",
        "height",
        "format",
        "brightness",
        "contrast",
        "sharpness",
        "white_border",
        "border_unif",
        "p_given",
        "pred",
        "p_pred",
        "cl_suggest",
        "zs_pred",
        "p_illustration",
        "p_absent",
        "p_offtopic",
        "p_offtopic_ext",
        "p_offtopic_clothing",
        "pixel_sha256",
    ]
    save_csv(out / "manifest.csv", rows, fields)
    kept = [r for r in rows if r["decision"] in ("keep", "relabel")]
    per_class = Counter(r["final_label"] for r in kept)
    summ = {
        "raw_images": len(rows),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "reasons": dict(Counter(r["reason"] for r in rows if r["reason"]).most_common()),
        "kept": len(kept),
        "kept_per_class": {
            "min": min(per_class.values()),
            "median": int(np.median(list(per_class.values()))),
            "max": max(per_class.values()),
        },
        "kept_per_source_domain": dict(Counter(r["domain"] for r in kept)),
        "kept_per_scene": dict(Counter(r["scene"] for r in kept)),
        "kept_flagged_digital": sum("digital" in r["flags"] for r in kept),
        "kept_flagged_offtopic_weak": sum("offtopic_weak" in r["flags"] for r in kept),
        "kept_flagged_ambiguous_pair": sum("ambiguous_pair" in r["flags"] for r in kept),
        "clip_model": "/".join(CLIP_MODEL),
        "thresholds": {
            "near_dup_cos": NEAR_DUP_COS,
            "near_dup_corr": NEAR_DUP_CORR,
            "near_dup_pix_cos": NEAR_DUP_PIX_COS,
            "near_dup_pix_corr": NEAR_DUP_PIX_CORR,
            "near_dup_crop_cos": NEAR_DUP_CROP_COS,
            "near_dup_crop_corr": NEAR_DUP_CROP_CORR,
            "absent_drop": ABSENT_DROP,
            "absent_soft": ABSENT_SOFT,
            "illustration_drop": ILLU_DROP,
            "digital_flag": ILLU_FLAG,
            "offtopic_drop": OFFTOPIC_DROP,
            "offtopic_flag": OFFTOPIC_FLAG,
            "offtopic_clothing_drop": OFFTOPIC_CLOTHING_DROP,
        },
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    save_csv(
        out / "class_counts.csv", [{"label": c, "kept": n} for c, n in sorted(per_class.items())]
    )
    print(json.dumps(summ, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="dir with <class>/<domain>/*.png")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stages = (
        ["scan", "embed", "dups", "labels", "content", "sheets", "finalize"]
        if a.stage == "all"
        else a.stage.split(",")
    )
    done = {
        "scan": "scan.csv",
        "embed": "clip_img.npy",
        "dups": "dups.csv",
        "labels": "labels.csv",
        "content": "content.csv",
    }
    for s in stages:
        if s in done and (a.out / done[s]).exists() and not a.force and a.stage == "all":
            print(f"[{s}] cached")
            continue
        print(f"[{s}]", flush=True)
        if s == "scan":
            stage_scan(a.raw, a.out)
        elif s == "embed":
            stage_embed(a.raw, a.out, a.batch)
        elif s == "dups":
            stage_dups(a.out)
        elif s == "labels":
            stage_labels(a.out, a.folds)
        elif s == "content":
            stage_content(a.out)
        elif s == "sheets":
            stage_sheets(a.raw, a.out)
        elif s == "finalize":
            stage_finalize(a.raw, a.out)


if __name__ == "__main__":
    main()
