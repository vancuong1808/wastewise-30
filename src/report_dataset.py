"""Final step of the Waste-30 data pipeline: report + dataset card for the packaged dataset.

Reads the package written by build_train_manifest.py plus the cleaning manifest, and writes
into <package>/report/ (and a copy in docs/report/):
  class-composition.png  images per class, stacked by domain
  cleaning-outcome.png   what happened to the 15,000 raw alistairking images
  extra-sources.png      train-only extras by source
  samples.png            8 random images per domain
  class_counts.csv, cleaning_outcome.csv, extra_sources.csv   (table view of the charts)
and README.md (dataset card), also used as the Kaggle dataset description.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
REPO = Path(__file__).resolve().parents[1]

# Validated categorical palette (light surface), fixed order; ink and grid tokens.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
DOMAINS = ["default", "real_world", "external", "stylized", "worn", "restored"]
DOMAIN_TEXT = {
    "default": "default: studio/product photos (alistairking)",
    "real_world": "real_world: in-context photos (alistairking)",
    "external": "external: reviewed photos from other sources",
    "stylized": "stylized: drawings, renders, digital pages",
    "worn": "worn: garment crops from people wearing clothes",
    "restored": "restored: clothing racks/piles",
}
OUTCOME_GROUPS = [
    ("kept (relabelled where needed)", None),
    ("duplicate copy", ["duplicate"]),
    ("same image filed under two classes", ["conflict_ambiguous_pair", "conflict_unresolved"]),
    ("off-topic", ["off_topic"]),
    ("target object absent", ["target_absent"]),
    ("drawing / graphic / template", None),   # matched by keyword below
    ("wrong object, people modelling, other", None),
]
GRAPHIC = ("illustration", "clip_art", "infographic", "collage", "promo", "banner", "poster",
           "template", "spec", "chart", "diagram", "digital", "render", "graphic", "catalog",
           "book_cover", "meme", "screenshot", "logo", "wallpaper")


def style(ax, axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def outcome_of(row):
    if row.decision != "drop":
        return OUTCOME_GROUPS[0][0]
    reason = str(row.reason).split("(")[0].split(";")[0].strip()
    for name, keys in OUTCOME_GROUPS[1:5]:
        if reason in keys:
            return name
    if any(k in reason for k in GRAPHIC):
        return OUTCOME_GROUPS[5][0]
    return OUTCOME_GROUPS[6][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, default=DATA / "final" / "waste30-clean")
    args = parser.parse_args()
    out = args.package / "report"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2})

    manifest = pd.read_csv(args.package / "manifest.csv")
    clean = pd.read_csv(DATA / "clean" / "manifest.csv")
    restore = pd.read_csv(REPO / "decisions/restore_trainonly.csv")

    # 1. Class composition
    counts = manifest.groupby(["label", "domain"]).size().unstack(fill_value=0).reindex(columns=DOMAINS, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["core"] = counts["default"] + counts["real_world"]
    counts = counts.sort_values("total")
    counts.to_csv(out / "class_counts.csv")
    fig, ax = plt.subplots(figsize=(9, 9.5))
    left = pd.Series(0, index=counts.index)
    for color, domain in zip(SERIES, DOMAINS):
        ax.barh(counts.index, counts[domain], left=left, height=0.72, color=color,
                edgecolor="white", linewidth=1.5, label=DOMAIN_TEXT[domain])
        left += counts[domain]
    for y, (name, total) in enumerate(counts.total.items()):
        ax.text(total + 6, y, str(total), va="center", fontsize=8, color=INK_2)
    style(ax)
    ax.set_xlabel("Images")
    ax.set_xlim(0, counts.total.max() * 1.08)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False, fontsize=8)
    ax.set_title(f"Waste-30 Clean: {len(manifest):,} images in 30 classes "
                 "(val/test are drawn from default + real_world only)", loc="left", fontsize=10, pad=58)
    fig.tight_layout()
    fig.savefig(out / "class-composition.png", dpi=150)
    plt.close(fig)

    # 2. Cleaning outcome of the raw 15,000
    clean["outcome"] = clean.apply(outcome_of, axis=1)
    crops = pd.read_csv(REPO / "decisions/worn_crops.csv")
    restored_ids = set(restore.id) - set(crops[~crops.keep].id)
    outcome = clean.outcome.value_counts().reindex([g for g, _ in OUTCOME_GROUPS]).fillna(0).astype(int)
    restored_by = clean[clean.id.isin(restored_ids)].outcome.value_counts().reindex(outcome.index).fillna(0).astype(int)
    table = pd.DataFrame({"images": outcome, "restored_train_only": restored_by})
    table.to_csv(out / "cleaning_outcome.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    order = table.index[::-1]
    ax.barh(order, table.images[order], height=0.6, color=SERIES[0], edgecolor="white", linewidth=1.5)
    for y, name in enumerate(order):
        n, r = table.images[name], table.restored_train_only[name]
        note = f"{n:,}" + (f"  ({r} restored as train-only)" if r else "")
        ax.text(n + 60, y, note, va="center", fontsize=8, color=INK_2)
    style(ax)
    ax.set_xlim(0, table.images.max() * 1.45)
    ax.set_xlabel("Raw alistairking images")
    ax.set_title(f"Cleaning outcome of the {len(clean):,} raw images", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "cleaning-outcome.png", dpi=150)
    plt.close(fig)

    # 3. Train-only extras by source
    extras = manifest[manifest.split_policy == "train_only"]
    sources = extras.source.value_counts()
    sources.rename("images").to_csv(out / "extra_sources.csv")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(sources) + 1.2))
    ax.barh(sources.index[::-1], sources.values[::-1], height=0.6, color=SERIES[2], edgecolor="white", linewidth=1.5)
    for y, n in enumerate(sources.values[::-1]):
        ax.text(n + 8, y, str(n), va="center", fontsize=8, color=INK_2)
    style(ax)
    ax.set_xlim(0, sources.max() * 1.12)
    ax.set_xlabel("Images (train only)")
    ax.set_title(f"Train-only extras by source: {len(extras):,} images", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "extra-sources.png", dpi=150)
    plt.close(fig)

    # 4. Samples per domain
    rng = random.Random(0)
    fig, axes = plt.subplots(len(DOMAINS), 8, figsize=(12, 1.7 * len(DOMAINS)))
    for row, domain in zip(axes, DOMAINS):
        pool = manifest[manifest.domain == domain]
        picks = pool.iloc[rng.sample(range(len(pool)), min(8, len(pool)))]
        for ax, (_, r) in zip(row, picks.iterrows()):
            ax.imshow(Image.open(args.package / r.path).convert("RGB"))
            ax.set_title(r.label.replace("_", " ")[:24], fontsize=6.5, color=INK_2)
        for ax in row:
            ax.axis("off")
        row[0].text(-0.08, 0.5, domain, transform=row[0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=110)
    plt.close(fig)

    # 5. Dataset card
    core = manifest[manifest.split_policy == "any"]
    lines = [
        "# Waste-30 Clean",
        "",
        "A cleaned and extended version of **Recyclable and Household Waste Classification** "
        "(alistairking, 15,000 images, 30 classes), built for honest benchmarking: no duplicate "
        "or cross-class copies, relabelled mistakes, and a clear split policy.",
        "",
        "## Contents",
        "",
        f"- **{len(manifest):,} images**, 30 classes, PNG/JPG; `manifest.csv` has one row per image.",
        f"- **Core ({len(core):,})**: alistairking `default` + `real_world` images that survived cleaning. "
        "Only these may go to validation/test.",
        f"- **Train-only extras ({len(extras):,})**: `external` reviewed photos from other licensed "
        "sources, plus alistairking images restored after review: `stylized` (clear drawings/renders/"
        "digital pages), `worn` (garment crops, faces removed), `restored` (clothing racks/piles).",
        "",
        "| domain | images | split policy |",
        "|---|---:|---|",
    ]
    for domain in DOMAINS:
        n = int((manifest.domain == domain).sum())
        lines.append(f"| {domain} | {n:,} | {'train/val/test' if domain in ('default', 'real_world') else 'train only'} |")
    lines += [
        "",
        "## manifest.csv",
        "",
        "| column | meaning |",
        "|---|---|",
        "| path | file path relative to this dataset's root |",
        "| label | class (after relabelling) |",
        "| domain | default, real_world, external, stylized, worn, restored |",
        "| group_id | near-duplicate group; keep a group in one split |",
        "| split_policy | `any` (core) or `train_only` |",
        "| source, license_note | origin and licence of each image |",
        "",
        "## How it was built",
        "",
        "1. `clean_waste30.py`: CLIP ViT-L/14 features, exact/near/flip duplicate groups, confident "
        "learning for label errors, zero-shot checks for absent/off-topic/graphic images, then visual review.",
        "2. External collection and review (`collect_external.py`, `ingest_external.py`, `review_external.py`, "
        "`balance_external.py`): licence-checked sources, leak-checked against all raw images, every image reviewed.",
        "3. Restore pass: dropped images with a clear object and a correct label came back as train-only; "
        "`crop_worn.py` crops garments out of people photos.",
        "4. `build_train_manifest.py` packages everything; `report_dataset.py` writes this card and the charts in `report/`.",
        "",
        "Splitting is done by the training notebook: core images are split 70/15/15 by class x domain using "
        "groups; train-only extras join train unless they are linked to a val/test image.",
        "",
        "## Cleaning outcome of the raw 15,000",
        "",
        "| outcome | images | restored as train-only |",
        "|---|---:|---:|",
    ]
    for name, r in table.iterrows():
        lines.append(f"| {name} | {r.images:,} | {r.restored_train_only} |")
    lines += [
        "",
        "## Licences and citation",
        "",
        "- alistairking images: educational, research and non-commercial use. Cite: Alistair King, "
        "www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification",
        "- External images keep their own licences (`license_note`), including CC BY / CC BY-SA, CC0, "
        "CC BY 2.0 (Open Images) and CC BY-NC-SA 4.0 (RealWaste). Use for non-commercial research only.",
        "",
        "Charts and tables: `report/`.",
    ]
    card = "\n".join(lines) + "\n"
    (args.package / "README.md").write_text(card, encoding="utf-8")
    meta_path = args.package / "dataset-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["description"] = card
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    docs = REPO / "docs/report"
    if docs.exists():
        shutil.rmtree(docs)
    shutil.copytree(out, docs)
    shutil.copy2(args.package / "README.md", docs / "README.md")
    print(table.to_string())
    print("report:", out)


if __name__ == "__main__":
    main()
