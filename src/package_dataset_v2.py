"""Package dataset v2 (train + frozen val/test) into a local canonical zip. Never uploads."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path("E:/cnntention-data/dataset-v2-package")
EXPECTED_FINGERPRINT = "66e614e382c1"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def resolve_train_file(row: dict, clean_root: Path) -> Path:
    cp = (row.get("canonical_path") or row.get("path") or "").replace("\\", "/")
    if row.get("origin") == "legacy":
        p = clean_root / cp.removeprefix("package/")
        if p.is_file():
            return p
    for col in ("asset_path", "local_path", "path"):
        val = (row.get(col) or "").strip()
        if val and Path(val).is_file():
            return Path(val)
    p = clean_root / cp.removeprefix("package/")
    if p.is_file():
        return p
    raise FileNotFoundError(f"Missing v2 train image: id={row.get('id')} canonical={cp}")


def package_dataset_v2(out_dir: Path = DEFAULT_OUT, dry_run: bool = False) -> dict:
    clean_root = ROOT / "data/final/waste30-clean"
    v2_manifest_path = ROOT / "decisions/dataset_v2_manifest.csv"
    split_path = ROOT / "results/upgrade-resnet50/cosine100-seed42-123/split.csv"
    g15_path = ROOT / "decisions/class_groups15.csv"
    vi_path = ROOT / "decisions/labels15_vi.csv"
    clean_manifest_path = clean_root / "manifest.csv"

    class_to_15 = {r["class"]: r["label15"] for r in load_csv(g15_path)}
    assert len(class_to_15) == 30 and len(set(class_to_15.values())) == 15

    v2_rows = load_csv(v2_manifest_path)
    assert len(v2_rows) == 8772, f"Expected 8772 v2 train rows, got {len(v2_rows)}"

    split_rows = load_csv(split_path)
    held_rows = [r for r in split_rows if r["split"] != "train"]
    held_lines = [f'{r["path"]},{r["split"]}' for r in sorted(held_rows, key=lambda x: x["path"])]
    fingerprint = hashlib.sha256("\n".join(held_lines).encode()).hexdigest()[:12]
    assert fingerprint == EXPECTED_FINGERPRINT, f"Held-out fingerprint mismatch: {fingerprint}"
    assert sum(r["split"] == "val" for r in held_rows) == 1193
    assert sum(r["split"] == "test" for r in held_rows) == 1181

    full_entries = []
    train_paths = set()
    train_shas = set()
    held_paths = set()
    held_shas = set()

    for r in held_rows:
        cp = r["path"].replace("\\", "/")
        src_file = clean_root / cp.removeprefix("package/")
        assert src_file.is_file(), f"Missing held-out file: {src_file}"
        digest = sha256_file(src_file)
        held_paths.add(cp)
        held_shas.add(digest)
        full_entries.append(dict(
            canonical_path=cp,
            source_file=str(src_file),
            fine_label=r["class"],
            label15=class_to_15[r["class"]],
            domain=r["domain"],
            source=r["source"],
            split=r["split"],
            split_policy="frozen_held_out",
            sha256=digest,
        ))

    for r in v2_rows:
        assert r.get("split", "train") == "train"
        cp = (r.get("canonical_path") or r.get("path") or "").replace("\\", "/")
        assert cp not in held_paths, f"Train overlaps held-out path: {cp}"
        src_file = resolve_train_file(r, clean_root)
        digest = (r.get("sha256") or "").strip() or sha256_file(src_file)
        assert digest not in held_shas, f"Train overlaps held-out sha256: {cp}"
        assert cp not in train_paths, f"Duplicate canonical_path in v2 train: {cp}"
        train_paths.add(cp)
        train_shas.add(digest)
        full_entries.append(dict(
            canonical_path=cp,
            source_file=str(src_file),
            fine_label=r.get("fine_label", ""),
            label15=r["label15"],
            domain="external_v2" if r.get("origin") != "legacy" else "legacy",
            source=r.get("source", ""),
            split="train",
            split_policy=r.get("split_policy", "train_only"),
            sha256=digest,
        ))

    summary = dict(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        total_images=len(full_entries),
        splits=dict(Counter(e["split"] for e in full_entries)),
        label15_train=dict(sorted(Counter(e["label15"] for e in full_entries if e["split"] == "train").items())),
        label15_val=dict(sorted(Counter(e["label15"] for e in full_entries if e["split"] == "val").items())),
        label15_test=dict(sorted(Counter(e["label15"] for e in full_entries if e["split"] == "test").items())),
        val_test_fingerprint=fingerprint,
        zip_path=str(out_dir / "dataset-v2.zip"),
    )

    if dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    full_manifest_path = out_dir / "manifest.csv"
    fields = ["canonical_path", "fine_label", "label15", "domain", "source", "split", "split_policy", "sha256"]
    with full_manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(full_entries)

    (out_dir / "dataset_v2_manifest.csv").write_bytes(v2_manifest_path.read_bytes())

    zip_path = out_dir / "dataset-v2.zip"
    tmp_zip = zip_path.with_suffix(".zip.pending")
    t0 = time.perf_counter()
    # PNG images are already compressed; ZIP_STORED is fast and avoids wasting CPU.
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(v2_manifest_path, "dataset_v2_manifest.csv")
        zf.write(full_manifest_path, "dataset_v2_full_manifest.csv")
        zf.write(clean_manifest_path, "package/manifest.csv")
        zf.write(g15_path, "class_groups15.csv")
        zf.write(vi_path, "labels15_vi.csv")
        for entry in full_entries:
            zf.write(entry["source_file"], entry["canonical_path"])
    tmp_zip.replace(zip_path)

    zip_size = zip_path.stat().st_size
    summary["zip_bytes"] = zip_size
    summary["zip_sha256"] = sha256_file(zip_path)
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "package_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Packaged {len(full_entries)} images -> {zip_path} ({zip_size / 1e6:.1f} MB) in {summary['elapsed_seconds']}s")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Package WasteWise dataset v2 (15 labels) locally.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    package_dataset_v2(args.out_dir, dry_run=args.dry_run)
