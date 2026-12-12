"""Package the cleaned Waste-30 data into one Kaggle dataset for training.

Inputs (on E:):
  clean/manifest.csv                  cleaned alistairking rows (keep / relabel / drop)
  external/external_manifest_v2.csv   audited external rows (train_only)

Output folder (upload as a private Kaggle dataset):
  manifest.csv     one row per usable image; `path` is relative to the folder of manifest.csv
  alistairking/... kept + restored alistairking images (only with --full, the default)
  external/...     accepted external images
  worn/...         garment crops of 'worn' clothing photos
  dataset-metadata.json

With --lite, alistairking images are not copied (root=alistairking): the notebook then
reads them from the original Kaggle input, relative to its `images/images` root.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw" / "images" / "images"
REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA / "final" / "waste30-clean")
    parser.add_argument("--slug", default="waste30-clean")
    parser.add_argument("--title", default="Waste-30 Clean (household waste, 30 classes)")
    parser.add_argument("--lite", action="store_true", help="do not copy alistairking images")
    args = parser.parse_args()
    username = json.loads((Path.home() / ".kaggle" / "credentials.json").read_text())["username"]

    base = pd.read_csv(DATA / "clean" / "manifest.csv")
    base = base[base.decision.isin(["keep", "relabel"])]
    base = pd.DataFrame({
        "path": base.path,
        "root": "alistairking",
        "label": base.final_label,
        "domain": base.domain,
        "group_id": "a_" + base.group_id.astype(str),
        "split_policy": "any",
        "source": "alistairking",
        "license_note": "",
    })

    # Dropped alistairking images restored as train-only extras (hand-reviewed by Claude):
    # stylized = clear drawings/renders/digital pages, worn = clothing on people,
    # restored = clothing racks/piles that were flagged off-topic.
    restore = pd.read_csv(REPO / "decisions" / "restore_trainonly.csv")
    restored = pd.DataFrame({
        "path": restore.path,
        "root": "alistairking",
        "label": restore.label,
        "domain": restore.domain,
        "group_id": "a_" + restore.group_id.astype(str),
        "split_policy": "train_only",
        "source": "alistairking_restored",
        "license_note": "",
    })
    # 'worn' images are replaced by garment crops (src/crop_worn.py: face removed, garment
    # scaled up). Crops that failed review are dropped. Crops ship inside this package.
    crops = pd.read_csv(REPO / "decisions" / "worn_crops.csv")
    good = set(crops[crops.keep].id)
    worn = restore.domain == "worn"
    keep_rows = ~worn | restore.id.isin(good)
    crop_files = {}
    for i in restore[worn & restore.id.isin(good)].id:
        crop_files[f"worn/{i}.png"] = DATA / "worn_crops" / f"{i}.png"
    restored.loc[worn, "path"] = [f"worn/{i}.png" for i in restore[worn].id]
    restored.loc[worn, "root"] = "external"
    restored.loc[worn, "source"] = "alistairking_worn_crop"
    restored = restored[keep_rows.values]
    base = pd.concat([base, restored], ignore_index=True)

    ext = pd.read_csv(DATA / "external" / "external_manifest_v2.csv")
    ext = ext[ext.decision.isin(["keep", "relabel"])]
    assert (ext.split_policy == "train_only").all()
    ext_paths = [f"external/{label}/{i:05d}{Path(p).suffix}"
                 for i, label, p in zip(ext.id, ext.final_label, ext.path)]
    ext_rows = pd.DataFrame({
        "path": ext_paths,
        "root": "external",
        "label": ext.final_label.values,
        "domain": "external",
        "group_id": ["e_" + str(g) for g in ext.group_id],
        "split_policy": "train_only",
        "source": ext.source.values,
        "license_note": ext.license_note.fillna("").values,
    })

    manifest = pd.concat([base, ext_rows], ignore_index=True)
    manifest.loc[manifest.root == "external", "root"] = "package"
    raw_files = {}
    if not args.lite:
        ak = manifest.root == "alistairking"
        raw_files = {f"alistairking/{p}": RAW / p for p in manifest.loc[ak, "path"]}
        manifest.loc[ak, "path"] = "alistairking/" + manifest.loc[ak, "path"]
        manifest.loc[ak, "root"] = "package"
    assert manifest.label.nunique() == 30, manifest.label.nunique()
    assert manifest.path.is_unique

    if args.out.exists():
        shutil.rmtree(args.out)
    for src, dst in zip(ext.path, ext_paths):
        target = args.out / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / "external" / src, target)
    for dst, src in list(crop_files.items()) + list(raw_files.items()):
        target = args.out / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    manifest.to_csv(args.out / "manifest.csv", index=False)
    (args.out / "dataset-metadata.json").write_text(json.dumps({
        "title": args.title,
        "id": f"{username}/{args.slug}",
        "subtitle": "Deduplicated, relabelled alistairking waste-30 + reviewed train-only extras",
        "licenses": [{"name": "other"}],
        "keywords": ["computer vision", "image", "environment"],
    }, indent=2), encoding="utf-8")

    counts = manifest.groupby(["label", "domain"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    print(counts.sort_values("total").to_string())
    print("rows:", len(manifest), "| out:", args.out)


if __name__ == "__main__":
    main()
