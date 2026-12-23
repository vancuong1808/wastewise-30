"""Build training/waste15_se_resnext50_d.ipynb: the training notebook with the FINAL configuration as defaults.

    python training/make_submission_notebook.py

Final configuration: SE-ResNeXt-50-D (32x4d), 15 labels, dataset cunity/waste30-v2r3w, cosine 100 epochs,
weight decay 0.1, patience 20, seeds 42/123/777. Every default can still be overridden with WASTE30_* environment variables.
The notebook is saved without outputs; run it (Colab, Kaggle or local GPU) or use training/colab/notebook_job.py to execute it
on Colab with papermill and keep the executed copy.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "waste30-clean-resnet.ipynb"
DST = ROOT / "waste15_se_resnext50_d.ipynb"

DEFAULTS = '''# ---- Final configuration of the submitted run (all overridable through WASTE30_* environment variables) ----
for _key, _value in dict(
        WASTE30_MODELS="resnext50_32x4d_arch", WASTE30_ARCH="d,se",          # SE-ResNeXt-50-D (32x4d)
        WASTE30_SEEDS="42,123,777", WASTE30_LABELS="15", WASTE30_STAGE="benchmark",
        WASTE30_WD="0.1", WASTE30_LR="1e-3", WASTE30_SCHEDULE="cosine", WASTE30_SAM="0", WASTE30_MIX="0",
        WASTE30_SMOKE="0").items():
    os.environ.setdefault(_key, _value)
# ---- Data: cunity/waste30-v2r3w on Kaggle (/kaggle/input/...), unpacked on Colab (/content/waste30-clean), or WASTE30_DATA_ROOT ----
if not os.environ.get("WASTE30_V2_MANIFEST"):
    import glob as _glob
    _hits = []
    if os.environ.get("WASTE30_DATA_ROOT"):
        _hits.append(os.path.join(os.environ["WASTE30_DATA_ROOT"], "dataset_v2r3w_manifest.csv"))
    _hits += ["/content/waste30-clean/dataset_v2r3w_manifest.csv"]
    _hits += sorted(_glob.glob("/kaggle/input/**/dataset_v2r3w_manifest.csv", recursive=True))
    _hits = [h for h in _hits if os.path.isfile(h)]
    assert _hits, "dataset_v2r3w_manifest.csv not found: attach cunity/waste30-v2r3w or set WASTE30_DATA_ROOT"
    os.environ["WASTE30_V2_MANIFEST"] = _hits[0]
    os.environ.setdefault("WASTE30_MANIFEST", os.path.join(os.path.dirname(_hits[0]), "manifest.csv"))
    print("DATA ROOT", os.path.dirname(_hits[0]))
'''

INTRO = '''# SE-ResNeXt-50-D (32x4d) trained from scratch on `waste30-v2r3w` (15 labels)

Final configuration of the project: hand-written SE-ResNeXt-50-D (stem ResNet-C, grouped bottleneck 32x4d, Squeeze-and-Excitation, ResNet-D shortcut), 25.56M parameters, no pretrained weights.
Recipe: AdamW lr 1e-3, weight decay 0.1, 5 warm-up epochs then cosine to epoch 100, label smoothing 0.1, EMA 0.998, class weights 1/sqrt(n), early stopping patience 20, selection by validation macro-F1, seeds 42/123/777.
Data: Kaggle `cunity/waste30-v2r3w` (10,335 train / 1,193 val / 1,181 test, frozen val/test fingerprint `66e614e382c1`).

Outputs written next to the notebook (`runs/...`, or `/kaggle/working`): `results.csv`, `summary.csv`, `per-class.csv`, `confused-pairs.csv`, `history-*.csv`, `predictions-*.csv`, `run-config.json`, charts (`learning-curves.png`, `benchmark.png`, `class-f1.png`, `confusion-matrix.png`, ...) and the checkpoints.
Explanation of the architecture: `docs/architecture-explained.md`; results of the reported run: `docs/results-waste15-se-resnext-d.md`.
'''


def main():
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    config = "".join(nb["cells"][1]["source"])
    for needle in ("EPOCHS = 80\n", "PATIENCE = 20 ", "MANIFEST_PATH ="):
        assert config.count(needle) == 1, needle
    config = config.replace("EPOCHS = 80\n", "EPOCHS = 100\n")
    config = config.replace("MANIFEST_PATH =", DEFAULTS + "\nMANIFEST_PATH =", 1)
    nb["cells"][1]["source"] = config.splitlines(keepends=True)
    loader = "".join(nb["cells"][8]["source"])
    needle = "workers = min(8, os.cpu_count() or 1) if kaggle else 0"
    assert loader.count(needle) == 1
    nb["cells"][8]["source"] = loader.replace(needle, "workers = 0 if os.name == \"nt\" else min(4, os.cpu_count() or 1)").splitlines(keepends=True)
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)})
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "submission", "exec")
            cell.update(outputs=[], execution_count=None)
    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", DST, len(nb["cells"]), "cells")


if __name__ == "__main__":
    main()
