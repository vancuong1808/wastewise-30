"""Prepare local Kaggle dataset directory E:/cnntention-data/kaggle-v2r3w/ from existing parts. Never uploads."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("E:/cnntention-data/kaggle-v2r3w")


def md5_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base_parts = json.loads((ROOT / "handoff/colab-upload-parts.json").read_text(encoding="utf-8"))
    extra_info = json.loads(Path("E:/cnntention-data/w30-v2/extra-parts.json").read_text(encoding="utf-8"))
    extra_parts = extra_info["parts"]

    all_parts = base_parts + extra_parts
    for p in all_parts:
        fp = Path(p["path"])
        assert fp.is_file() and md5_file(fp) == p["md5"], f"MD5 mismatch: {p['name']}"
        with zipfile.ZipFile(fp) as zf:
            for member in zf.infolist():
                dest = (OUT / member.filename).resolve()
                assert dest.is_relative_to(OUT.resolve())
                if not dest.exists() or dest.stat().st_size != member.file_size:
                    zf.extract(member, OUT)

    # Verify manifest.csv (10,448 legacy) and dataset_v2r3w_manifest.csv (10,335 train)
    legacy_rows = list(csv.DictReader((OUT / "manifest.csv").open(encoding="utf-8")))
    assert len(legacy_rows) == 10448
    assert all((OUT / r["path"]).is_file() for r in legacy_rows)

    v2_rows = list(csv.DictReader((OUT / "dataset_v2r3w_manifest.csv").open(encoding="utf-8-sig")))
    assert len(v2_rows) == 10335
    for r in v2_rows:
        rel = (r.get("canonical_path") or r.get("path") or "").replace("\\", "/").removeprefix("package/")
        assert (OUT / rel).is_file(), f"Missing v2r3w file: {rel}"

    # Write dataset-metadata.json for Kaggle (private, mixed license)
    meta = {
        "title": "Waste30 v2r3w (15-label train + frozen val/test)",
        "id": "cunity/waste30-v2r3w",
        "isPrivate": True,
        "licenses": [{"name": "other", "description": "mixed, see manifest"}],
    }
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Count total image files & disk size
    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    all_files = [f for f in OUT.rglob("*") if f.is_file()]
    img_files = [f for f in all_files if f.suffix.lower() in img_exts]
    total_bytes = sum(f.stat().st_size for f in all_files)
    summary = dict(
        out_dir=str(OUT),
        total_files=len(all_files),
        image_files=len(img_files),
        legacy_manifest_rows=len(legacy_rows),
        v2r3w_train_rows=len(v2_rows),
        total_mb=round(total_bytes / 1e6, 2),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
