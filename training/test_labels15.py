"""Pytest suite for WASTE30_LABELS=15 (dataset v2) and default 30-class regression safety."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NB_PATH = ROOT / "training/waste30-clean-resnet.ipynb"


def _load_nb():
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def _exec_cell1(env_overrides: dict, tmp_path: Path):
    nb = _load_nb()
    saved = {}
    keys = set(env_overrides) | {
        "WASTE30_LABELS", "WASTE30_V2_MANIFEST", "WASTE30_MANIFEST", "WASTE30_MODELS",
        "WASTE30_SEEDS", "WASTE30_SCHEDULE", "WASTE30_SAM", "WASTE30_MIX",
        "WASTE30_WD", "WASTE30_SMOKE", "WASTE30_HIER", "WASTE30_STAGE",
    }
    for k in keys:
        saved[k] = os.environ.get(k)
        if k in env_overrides:
            os.environ[k] = str(env_overrides[k])
        else:
            os.environ.pop(k, None)
    orig_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        ns = {}
        exec("".join(nb["cells"][1]["source"]), ns)
        return ns
    finally:
        os.chdir(orig_cwd)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_default_30_class_unchanged(tmp_path):
    ns = _exec_cell1({}, tmp_path)
    assert ns["LABELS_MODE"] == 30
    assert ns["NUM_CLASSES"] == 30
    assert "-l15" not in ns["out"].name
    assert ns["SCHEDULE"] == "cosine"
    assert not ns["SAM"] and not ns["MIX"]


def test_labels15_config_and_suffix(tmp_path):
    # Cách 1: baseline cosine 100, wd 0.1, patience 20
    ns1 = _exec_cell1({
        "WASTE30_LABELS": "15",
        "WASTE30_MODELS": "resnet18",
        "WASTE30_WD": "0.1",
        "WASTE30_SEEDS": "42,123,777",
    }, tmp_path)
    assert ns1["LABELS_MODE"] == 15
    assert ns1["NUM_CLASSES"] == 15
    assert "-l15" in ns1["out"].name
    assert ns1["PATIENCE"] == 20
    assert abs(ns1["WEIGHT_DECAY"] - 0.1) < 1e-9
    assert ns1["TRAIN_SEEDS"] == (42, 123, 777)

    # Cách 2: two-phase + Mixup/CutMix + SAM
    ns2 = _exec_cell1({
        "WASTE30_LABELS": "15",
        "WASTE30_MODELS": "resnet50",
        "WASTE30_WD": "0.1",
        "WASTE30_SCHEDULE": "two_phase",
        "WASTE30_MIX": "1",
        "WASTE30_SAM": "1",
        "WASTE30_SEEDS": "42,123,777",
    }, tmp_path)
    assert ns2["NUM_CLASSES"] == 15
    assert ns2["SCHEDULE"] == "two_phase"
    assert ns2["MIX"] is True and ns2["SAM"] is True
    assert "-twophase-sam-mix" in ns2["out"].name
    assert "-l15" in ns2["out"].name


def test_label15_mapping_and_vi_names():
    with (ROOT / "decisions/class_groups15.csv").open(encoding="utf-8-sig") as f:
        g15 = {r["class"]: r["label15"] for r in csv.DictReader(f)}
    with (ROOT / "decisions/labels15_vi.csv").open(encoding="utf-8-sig") as f:
        vi = {r["label15"]: r["ten_tieng_viet"] for r in csv.DictReader(f)}
    assert len(g15) == 30
    assert len(set(g15.values())) == 15
    assert set(g15.values()) == set(vi.keys())


def test_val_test_fingerprint_and_no_train_leak():
    with (ROOT / "results/upgrade-resnet50/cosine100-seed42-123/split.csv").open(encoding="utf-8-sig") as f:
        split_rows = list(csv.DictReader(f))
    held = [r for r in split_rows if r["split"] != "train"]
    assert sum(r["split"] == "val" for r in held) == 1193
    assert sum(r["split"] == "test" for r in held) == 1181
    lines = [f'{r["path"]},{r["split"]}' for r in sorted(held, key=lambda r: r["path"])]
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12] == "66e614e382c1"

    held_paths = {r["path"].replace("\\", "/") for r in held}
    clean_root = ROOT / "data/final/waste30-clean"
    held_shas = set()
    for r in held:
        p = clean_root / r["path"].removeprefix("package/")
        with p.open("rb") as stream:
            held_shas.add(hashlib.file_digest(stream, "sha256").hexdigest())

    with (ROOT / "decisions/dataset_v2_manifest.csv").open(encoding="utf-8-sig") as f:
        v2_rows = list(csv.DictReader(f))
    assert len(v2_rows) == 8772
    assert {r["split"] for r in v2_rows} == {"train"}
    assert len({r["label15"] for r in v2_rows}) == 15

    v2_paths = {(r["canonical_path"] or r["path"]).replace("\\", "/") for r in v2_rows}
    v2_shas = {r["sha256"] for r in v2_rows if r.get("sha256")}
    assert not (v2_paths & held_paths), "Train path overlaps val/test!"
    assert not (v2_shas & held_shas), "Train SHA-256 overlaps val/test!"


def test_models_output_15_classes():
    from training.arch import create_model
    x = torch.randn(2, 3, 224, 224)
    for arch_name in ("resnet18", "resnet34", "resnet50"):
        m = create_model(arch_name, 15, frozenset(), 0.1, None, 0.2)
        out = m(x)
        assert out.shape == (2, 15), (arch_name, out.shape)


def test_notebook_compiles_and_batch_supports_l15():
    nb = _load_nb()
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{idx}", "exec")

    spec = importlib.util.spec_from_file_location("colab_batch", ROOT / "training/colab/batch.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    batch.JOBS["_test_l15"] = dict(
        model="resnet18", wd=0.1, hours=2, labels=15, schedule="two_phase", mix=1, sam=1,
        v2_manifest="/content/dataset-v2/dataset_v2_manifest.csv",
    )
    try:
        cells = batch.model_cells("_test_l15", [42])
        assert "'WASTE30_LABELS': '15'" in cells[1]
        assert "assert NUM_CLASSES == 15" in cells[13]
    finally:
        batch.JOBS.pop("_test_l15", None)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for fn in (
            lambda: test_default_30_class_unchanged(tp),
            lambda: test_labels15_config_and_suffix(tp),
            test_label15_mapping_and_vi_names,
            test_val_test_fingerprint_and_no_train_leak,
            test_models_output_15_classes,
            test_notebook_compiles_and_batch_supports_l15,
        ):
            fn()
    print("PASS all 6 tests in test_labels15.py")
