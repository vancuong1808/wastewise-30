"""Collect lightweight artefacts of the 15-label (v2r3w) architecture experiments into results/arch-15c-v2r3w/.

No checkpoints (.pt), logs or images of the dataset are copied. Run from the repo root:
    python src/collect_arch_v2r3w.py
"""
import glob
import shutil
from pathlib import Path

W30 = Path("E:/cnntention-data/w30-v2")
KAG = Path("E:/cnntention-data/kaggle-out")
OUT = Path("results/arch-15c-v2r3w")
KEEP = ("results.csv", "summary.csv", "per-class.csv", "confused-pairs.csv", "run-config.json",
        "learning-curves.png", "class-f1.png", "confusion-matrix.png")
# name -> list of (seed, directory containing results.csv)
RUNS = {
    "resnet50": [(42, W30 / "w30-batch-v2r3w-r50-s42"), (777, W30 / "w30-batch-v2r3w-r50-s777")],
    "resnet50-d": [(42, W30 / "w30-batch-v2r3w-a1d-s42")],
    "se-resnet50": [(42, W30 / "w30-batch-v2r3w-se-r50-s42")],
    "se-resnet50-d": [(42, KAG / "se"), (123, KAG / "se123"), (777, KAG / "se777")],
    "se-resnet50-d-droppath-dropout": [(42, W30 / "w30-batch-v2r3w-sed-reg-s42")],
    "resnext50": [(42, KAG / "resnext50")],
    "res2net50": [(42, KAG / "res2net50")],
    "se-resnext50-d": [(42, W30 / "w30-batch-v2r3w-se-rxd-s42"), (777, W30 / "w30-batch-v2r3w-se-rxd-s777")],
    "resnet50-two-phase-mixup-sam": [(42, W30 / "w30-batch-v2r3w-r50-c2-s42")],
}


def find_dir(root: Path) -> Path | None:
    hits = sorted(Path(p).parent for p in glob.glob(str(root / "**" / "per-class.csv"), recursive=True))
    return hits[-1] if hits else None


for name, runs in RUNS.items():
    for seed, root in runs:
        src = find_dir(root)
        if src is None:
            print("missing", name, seed, root)
            continue
        dst = OUT / name / f"seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        for pattern in KEEP + ("predictions-*.csv", "history-*.csv"):
            for f in src.glob(pattern):
                shutil.copy2(f, dst / f.name)
        print("ok", name, seed, "<-", src)
