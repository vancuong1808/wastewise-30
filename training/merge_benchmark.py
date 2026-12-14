"""Gộp các lần benchmark chạy riêng từng model: python merge_benchmark.py <thư mục tải về>"""
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

root = Path(sys.argv[1])
runs = sorted(p.parent for p in root.rglob("results.csv") if p.parent.name != "merged")
assert runs, f"Không có results.csv trong {root}"
configs = [json.loads((r / "run-config.json").read_text(encoding="utf-8")) for r in runs]
for key in ("split_fingerprint", "train_extras", "epochs", "smoke"):
    values = {json.dumps(c[key]) for c in configs}
    assert len(values) == 1, f"Các lần chạy khác {key}: {values}"

results = pd.concat([pd.read_csv(r / "results.csv") for r in runs], ignore_index=True)
history = pd.concat([pd.read_csv(r / "history.csv") for r in runs], ignore_index=True)
assert not results.duplicated(["model", "seed"]).any(), "Trùng (model, seed) giữa các thư mục"
models = sorted(results["model"].unique())
out = root / "merged"
out.mkdir(exist_ok=True)

keys = [f"{s}_{m}" for s in ("train", "val", "test") for m in ("accuracy", "macro_f1")]
keys += ["test_default_accuracy", "test_real_world_accuracy"]
summary = (results.groupby("model")[keys].agg(["mean", "std"]) * 100).round(2)
summary.columns = [f"{k}_{stat}_pct" for k, stat in summary.columns]
summary.insert(0, "runs", results.groupby("model").size())
summary.to_csv(out / "summary.csv")
results.to_csv(out / "results.csv", index=False)
print(summary.T.to_string())

correct = {}
for r in runs:
    for path in r.glob("predictions-*.csv"):
        name, seed = path.stem.removeprefix("predictions-").rsplit("-seed", 1)
        correct[name, int(seed)] = pd.read_csv(path).set_index("path")["correct"]
comparisons = []
for a, b in itertools.combinations(models, 2):
    for seed in sorted(set(results[results.model == a].seed) & set(results[results.model == b].seed)):
        x, y = correct[a, seed], correct[b, seed].loc[correct[a, seed].index]
        only_b, only_a = int((y & ~x).sum()), int((x & ~y).sum())
        comparisons.append(dict(reference=a, model=b, seed=seed, delta_accuracy_pp=100 * (y.mean() - x.mean()),
                                mcnemar_p=binomtest(only_b, only_a + only_b).pvalue if only_a + only_b else 1.0))
if comparisons:
    pd.DataFrame(comparisons).to_csv(out / "comparisons.csv", index=False)
    print(pd.DataFrame(comparisons).to_string(index=False))

colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}
fig, axes = plt.subplots(len(models), 3, figsize=(15, 3.3 * len(models)), squeeze=False)
for row, name in zip(axes, models):
    for ax, metric in zip(row, ("loss", "accuracy", "macro_f1")):
        for split, color in colors.items():
            curve = history[history.model == name].groupby("epoch")[f"{split}_{metric}"].agg(["mean", "min", "max"])
            ax.plot(curve.index, curve["mean"], color=color, label=split)
            ax.fill_between(curve.index, curve["min"], curve["max"], color=color, alpha=0.2)
        ax.set(title=f"{name} · {metric}", xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "learning-curves.png", dpi=140)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric in zip(axes, ("accuracy", "macro_f1")):
    for k, (split, color) in enumerate(colors.items()):
        key = f"{split}_{metric}"
        bars = ax.bar(np.arange(len(models)) + (k - 1) * 0.27, summary.loc[models, f"{key}_mean_pct"], 0.27,
                      yerr=summary.loc[models, f"{key}_std_pct"].fillna(0), capsize=3, color=color, label=split)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(range(len(models)), models)
    ax.set(title=f"Train / val / test · {metric}", ylabel="%", ylim=(0, 108))
    ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=140)
print("->", out)
