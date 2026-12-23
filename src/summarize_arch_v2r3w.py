"""Summarise results/arch-15c-v2r3w/ (15-label v2r3w architecture experiments).

Writes summary.csv (one row per run), aggregate.csv (mean/std over seeds) and mcnemar.csv (paired exact test of
SE-ResNeXt-50-D vs ResNet-50 on the shared test set), plus per-class-f1.csv. Run from the repo root.
Seeds whose full artefacts were lost (SE-ResNeXt-50-D seed 123, SE-ResNet-101-D seed 42) use the numbers printed
in the training log; they are flagged source=log.
"""
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path("results/arch-15c-v2r3w")
COLS = ["val_macro_f1", "test_accuracy", "test_macro_f1", "test_default_accuracy", "test_real_world_accuracy",
        "test_real_world_macro_f1", "train_accuracy", "best_epoch", "parameters", "train_minutes"]
LOG_ROWS = [  # from the training logs; see NOTE.md next to each run
    dict(model="se-resnext50-d", seed=123, val_macro_f1=.8554, test_accuracy=.8569, test_macro_f1=.8484,
         test_default_accuracy=.8854, test_real_world_accuracy=.8273, parameters=25560863, train_minutes=99.5, source="log"),
    dict(model="se-resnet101-d", seed=42, val_macro_f1=.8510, test_accuracy=.8408, test_macro_f1=.8369,
         test_default_accuracy=.8754, test_real_world_accuracy=.8048, parameters=47300000, train_minutes=150.1, source="log"),
]


def git_show(path: str) -> str:
    return subprocess.run(["git", "show", f"origin/feat/waste15-v2r3w-baselines:{path}"], capture_output=True,
                          text=True, check=True, encoding="utf-8").stdout


rows = []
for csv in sorted(ROOT.glob("*/seed*/results.csv")):
    df = pd.read_csv(csv).iloc[-1]
    r = {"model": csv.parts[-3], "seed": int(df["seed"]), "source": "csv"}
    r.update({c: float(df[c]) for c in COLS if c in df})
    rows.append(r)
rows += LOG_ROWS
base = pd.read_csv(io.StringIO(git_show("results/baseline-3models-15c-wd01/r50/results.csv")))
for _, b in base.iterrows():
    r = {"model": "resnet50-ref-branch", "seed": int(b["seed"]), "source": "branch feat/waste15-v2r3w-baselines"}
    r.update({c: float(b[c]) for c in COLS if c in b})
    rows.append(r)
summary = pd.DataFrame(rows).sort_values(["model", "seed"])
summary.to_csv(ROOT / "summary.csv", index=False)

agg = summary.groupby("model").agg(
    seeds=("seed", "count"),
    **{f"{c}_mean": (c, "mean") for c in ["val_macro_f1", "test_accuracy", "test_macro_f1"]},
    **{f"{c}_std": (c, lambda x: x.std(ddof=1)) for c in ["val_macro_f1", "test_accuracy", "test_macro_f1"]},
).round(4).reset_index()
agg.to_csv(ROOT / "aggregate.csv", index=False)
print(agg.to_string(index=False))


def preds(model, seed):
    f = next((ROOT / model / f"seed{seed}").glob("predictions-*.csv"))
    return pd.read_csv(f).set_index("path")["correct"].astype(bool)


def ref_preds(seed):
    t = pd.read_csv(io.StringIO(git_show(f"results/baseline-3models-15c-wd01/r50/predictions-resnet50-seed{seed}.csv")))
    key = "path" if "path" in t else t.columns[0]
    return t.set_index(key)["correct"].astype(bool)


out = []
for seed in (42, 777):
    a = preds("se-resnext50-d", seed)
    for label, b in (("resnet50 (this repo, same pipeline)", preds("resnet50", seed)),
                     ("resnet50 (branch feat/waste15-v2r3w-baselines)", ref_preds(seed))):
        b = b.reindex(a.index)
        n10 = int((a & ~b).sum()); n01 = int((~a & b).sum())
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        out.append(dict(seed=seed, vs=label, n_test=len(a), acc_se_resnext_d=round(a.mean(), 4), acc_other=round(b.mean(), 4),
                        only_se_resnext_d_correct=n10, only_other_correct=n01, mcnemar_exact_p=p))
pd.DataFrame(out).to_csv(ROOT / "mcnemar.csv", index=False)
print(pd.DataFrame(out).to_string(index=False))

pc = []
for model in ("resnet50", "se-resnet50-d", "se-resnext50-d"):
    for f in sorted((ROOT / model).glob("seed*/per-class.csv")):
        d = pd.read_csv(f); d["model"] = model; pc.append(d[["model", "seed", "class_name", "f1", "support"]])
pcd = pd.concat(pc).groupby(["class_name", "model"])["f1"].mean().unstack().round(4)
pcd["delta_se_resnext_d_vs_resnet50"] = (pcd["se-resnext50-d"] - pcd["resnet50"]).round(4)
pcd.to_csv(ROOT / "per-class-f1.csv")
print(pcd.to_string())
