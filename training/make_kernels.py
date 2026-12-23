"""Generate local self-contained experiments; this script never contacts Kaggle."""
import copy
import json
from pathlib import Path


EXPERIMENTS = [
    ("r18-wd01", "resnet18", "", "42,123,777", {"WASTE30_WD": "0.1"}),
    ("r34-wd01", "resnet34", "", "42,123,777", {"WASTE30_WD": "0.1"}),
    ("a1-d", "resnet50", "d", "42", {}),
    ("a1-d-wd01", "resnet50", "d", "42,123,777", {"WASTE30_WD": "0.1"}),
    ("a2-eca", "resnet50", "eca", "42", {}),
    ("a3-regularizers", "resnet50", "dropout,droppath", "42", {"WASTE30_DROP_PATH": "0.05"}),
    ("a4-full-head", "resnet50", "d,eca,gem,ms,dropout", "42", {}),
    ("h1-head", "resnet50", "gem,ms", "42", {}),
    ("b-regnety4gf", "regnety4gf", "", "42", {}),
    ("c1-inceptionnext", "inceptionnext_tiny", "", "42", {}),
    # Official CvT YAML uses LR 2.5e-4/300 epochs, not a verified 5e-4/100ep recipe.
    ("c2-cvt13", "cvt13", "", "42", {}),
]

EXPERIMENTS_L15 = [
    # Cách 1: baseline hiện tại (cosine 100, wd 0.1, patience 20)
    ("r18-l15-base", "resnet18", "", "42,123,777", {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
    ("r34-l15-base", "resnet34", "", "42,123,777", {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
    ("r50-l15-base", "resnet50", "", "42,123,777", {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
    # Cách 2: two-phase + Mixup/CutMix + SAM
    ("r18-l15-mixsam", "resnet18", "", "42,123,777",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1", "WASTE30_SCHEDULE": "two_phase", "WASTE30_MIX": "1", "WASTE30_SAM": "1"}),
    ("r34-l15-mixsam", "resnet34", "", "42,123,777",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1", "WASTE30_SCHEDULE": "two_phase", "WASTE30_MIX": "1", "WASTE30_SAM": "1"}),
    ("r50-l15-mixsam", "resnet50", "", "42,123,777",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1", "WASTE30_SCHEDULE": "two_phase", "WASTE30_MIX": "1", "WASTE30_SAM": "1"}),
    # Kaggle v2r3w (10.335 train, 15 nhãn, cosine 100, wd 0.1, patience 20, seed 42)
    ("v2r3w-resnext50-s42", "resnext50_32x4d", "", "42",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
    ("v2r3w-res2net50-s42", "res2net50_26w_4s", "", "42",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
    ("v2r3w-se-resnet-d-s42", "resnet50", "d,se", "42",
     {"WASTE30_LABELS": "15", "WASTE30_WD": "0.1"}),
]


def plan_experiments(experiments, ratios):
    for name, model, flags, seeds, overrides in experiments:
        seed_list = seeds.split(",")
        assert 1 <= len(seed_list) <= 3
        per_seed = 85 / 80 * 100 / 60 * ratios.get((model, flags), 1.0)
        # Three seeds share a kernel only when their estimated session fits the budget.
        groups = ([seed_list[:2], seed_list[2:]]
                  if len(seed_list) == 3 and per_seed * 3 >= 4.5 else [seed_list])
        for group in groups:
            hours = per_seed * len(group)
            assert len(group) <= 2 or hours < 4.5
            kernel_name = name if len(groups) == 1 else name + "-s" + "-".join(group)
            yield kernel_name, model, flags, ",".join(group), overrides, hours


def make_kernels(labels=30):
    assert labels in (30, 15), labels
    root = Path(__file__).resolve().parent
    template = json.loads((root / "waste30-clean-resnet.ipynb").read_text(encoding="utf-8"))
    evidence = root.parent / "handoff/test_arch_results.json"
    ratios = {("resnet18", ""): 0.4, ("resnet34", ""): 0.65}
    if evidence.exists():
        tests = json.loads(evidence.read_text(encoding="utf-8"))["results"]
        ratios.update({(r["model"], r["arch"]): r["time_ratio_per_image"] for r in tests})
    print("kernel                 model                ARCH                         seeds  est.session-h  est.T4-GPU-h")
    experiments = EXPERIMENTS if labels == 30 else EXPERIMENTS_L15
    for name, model, flags, seeds, overrides, hours in plan_experiments(experiments, ratios):
        notebook = copy.deepcopy(template)
        env = dict(WASTE30_MODELS=model, WASTE30_ARCH=flags, WASTE30_SEEDS=seeds,
                   WASTE30_SCHEDULE="cosine", WASTE30_SAM="0", WASTE30_MIX="0")
        env.update(overrides)
        config = "".join(notebook["cells"][1]["source"])
        marker = "MANIFEST_PATH ="
        defaults = "# Generated experiment defaults; user environment may override them.\n"
        defaults += "".join(f"os.environ.setdefault({key!r}, {value!r})\n" for key, value in env.items())
        if name.startswith("v2r3w-"):
            defaults += (
                "if not os.environ.get('WASTE30_V2_MANIFEST'):\n"
                "    import glob as _g\n"
                "    _hits = sorted(_g.glob('/kaggle/input/**/dataset_v2r3w_manifest.csv', recursive=True))\n"
                "    assert _hits, 'dataset_v2r3w_manifest.csv not found under /kaggle/input'\n"
                "    os.environ['WASTE30_V2_MANIFEST'] = _hits[0]\n"
                "    os.environ.setdefault('WASTE30_MANIFEST', os.path.join(os.path.dirname(_hits[0]), 'manifest.csv'))\n"
                "    print('DATA ROOT', os.path.dirname(_hits[0]), os.listdir(os.path.dirname(_hits[0]))[:20])\n"
            )
        assert config.count(marker) == 1
        config = config.replace(marker, defaults + "\n" + marker, 1)
        assert config.count("EPOCHS = 80\n") == 1 and config.count("PATIENCE = 20 ") == 1
        config = config.replace("EPOCHS = 80\n", "EPOCHS = 100\n").replace("PATIENCE = 20 ", "PATIENCE = 20 " if "WASTE30_WD" in overrides else "PATIENCE = 100 ")
        notebook["cells"][1]["source"] = config.splitlines(keepends=True)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), name, "exec")
                cell.update(outputs=[], execution_count=None)
        notebook["metadata"]["kaggle"].update(isGpuEnabled=True, isInternetEnabled=False)
        ds_sources = ["cunity/waste30-v2r3w"] if name.startswith("v2r3w-") else ["cunity/waste30-clean"]
        metadata = dict(id=f"cunity/waste30-arch-{name}", title=f"waste30-arch-{name}",
                        code_file="nb.ipynb", language="python", kernel_type="notebook",
                        is_private=True, enable_gpu=True, enable_internet=False,
                        machine_shape="NvidiaTeslaT4", dataset_sources=ds_sources,
                        competition_sources=[], kernel_sources=[])
        folder = root / "kernels" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "nb.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"{name:23} {model:20} {flags or '-':28} {seeds:5} {hours:12.2f} {2 * hours:13.2f}")
    print("Estimates extrapolate short RTX3050 tests from R50 T4x2 85min/80ep; not a T4 benchmark or runtime guarantee.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=int, choices=[30, 15], default=30)
    args = ap.parse_args()
    budget_case = [("check", "resnet18", "", "42,123,777", {})]
    assert [row[3] for row in plan_experiments(budget_case, {})] == ["42,123", "777"]
    assert [row[3] for row in plan_experiments(budget_case, {("resnet18", ""): 0.4})] == ["42,123,777"]
    make_kernels(labels=args.labels)
