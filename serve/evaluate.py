"""Run the serving pipeline on a fixed split and compare with the numbers reported in training.

    python serve/evaluate.py --split test    # must reproduce the reported test accuracy
    python serve/evaluate.py --split val     # use val to choose the "not sure" threshold (never test)

Paths in split.csv look like `package/alistairking/...`; images live under --data-root without the `package/` prefix.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import Classifier, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--split-csv", default="E:/cnntention-data/w30-v2/w30-batch-v2r3w-se-rxd-s42/attempt-1/cos100-es20-wd-0.1/split.csv")
ap.add_argument("--data-root", default="E:/cnntention-data/kaggle-v2r3w")
ap.add_argument("--saved-predictions", default="", help="predictions-*.csv from training to compare with (test only)")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out", default="")
args = ap.parse_args()

torch.set_num_threads(4)
clf = Classifier()
split = pd.read_csv(args.split_csv)
mapping = dict(pd.read_csv(Path(__file__).resolve().parents[1] / "decisions" / "class_groups15.csv").values)
split["class15"] = split["class"].map(mapping)
assert split["class15"].notna().all(), "unmapped 30-class names"
split = split[split["split"] == args.split].reset_index(drop=True)
rows = []
for start in range(0, len(split), args.batch):
    chunk = split.iloc[start:start + args.batch]
    batch = []
    for p in chunk["path"]:
        with Image.open(Path(args.data_root) / p.removeprefix("package/")) as im:
            batch.append(clf.preprocess(im))
    probs = clf.probabilities(torch.stack(batch))
    conf, idx = probs.max(1)
    for (_, r), c, i in zip(chunk.iterrows(), conf.tolist(), idx.tolist()):
        rows.append(dict(path=r["path"], y_true=r["class15"], y_pred=clf.classes[i], confidence=c, domain=r["domain"]))
    print(f"{len(rows)}/{len(split)}", end="\r", flush=True)
df = pd.DataFrame(rows)
df["correct"] = df["y_true"] == df["y_pred"]
print()
print(f"{args.split}: n={len(df)}  accuracy={df['correct'].mean():.4f}")
print(df.groupby("domain")["correct"].agg(["mean", "size"]).round(4).to_string())
if args.saved_predictions:
    saved = pd.read_csv(args.saved_predictions).set_index("path")
    m = df.set_index("path").join(saved[["y_pred", "confidence"]].add_suffix("_saved"))
    print(f"agreement with training predictions: {(m['y_pred'] == m['y_pred_saved']).mean():.4f}; "
          f"max |confidence diff| = {(m['confidence'] - m['confidence_saved']).abs().max():.4f}")
print("\nconfidence threshold -> coverage / accuracy of accepted images / accuracy of rejected")
for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    keep = df["confidence"] >= t
    rej = (~keep).sum()
    print(f"  {t:.1f}: coverage {keep.mean():.3f}  acc_accepted {df.loc[keep, 'correct'].mean():.4f}  "
          f"acc_rejected {df.loc[~keep, 'correct'].mean() if rej else float('nan'):.4f} (n_rej={rej})")
if args.out:
    df.to_csv(args.out, index=False)
