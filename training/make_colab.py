"""Prepare the missing baseline seed for Colab; never starts a remote runtime."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REFERENCE = json.loads((ROOT.parent / "results/upgrade-resnet50/cosine100-seed42-123/run-config.json").read_text(encoding="utf-8"))
nb = json.loads((ROOT / "kernels/baseline-s777/nb.ipynb").read_text(encoding="utf-8"))


def replace_cell(index, old, new):
    source = "".join(nb["cells"][index]["source"])
    assert source.count(old) == 1, (index, old)
    nb["cells"][index]["source"] = source.replace(old, new).splitlines(keepends=True)


setup = '''import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from google.colab import drive
drive.mount("/content/drive")

# Put the same packaged dataset here; no Kaggle credentials are needed.
DRIVE_PROJECT = Path("/content/drive/MyDrive/WasteWise-30")
DATASET_DIR = DRIVE_PROJECT / "waste30-clean"
DATASET_ZIP = DRIVE_PROJECT / "waste30-clean.zip"
DATASET_PARTS = sorted(DRIVE_PROJECT.glob("waste30-clean.part*.zip"))
SAVE_DIR = DRIVE_PROJECT / "results/cosine100-seed777-colab"
if (SAVE_DIR / "COMPLETE.json").exists():
    raise RuntimeError(f"Run already complete: {SAVE_DIR}; do not spend GPU on a duplicate.")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = "/content/cache/huggingface"
os.environ["TORCH_HOME"] = "/content/cache/torch"
os.environ["PIP_CACHE_DIR"] = "/content/cache/pip"

import torch
import torchvision
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime before running this notebook.")
environment = dict(platform=platform.platform(), python=platform.python_version(),
    torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(),
    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for package in ("numpy", "pillow", "scipy", "matplotlib"):
    environment[package] = importlib.metadata.version(package)
environment["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
(SAVE_DIR / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
print(json.dumps(environment, indent=2))
if torch.cuda.device_count() != 2:
    print("Hardware deviation: original run used 2 T4s; keep global batch128, log actual GPUs.")

local_data = Path("/content/waste30-clean")
if not (local_data / "manifest.csv").exists():
    if DATASET_DIR.is_dir() and (DATASET_DIR / "manifest.csv").is_file():
        shutil.copytree(DATASET_DIR, local_data, dirs_exist_ok=True)
    elif DATASET_ZIP.is_file() or DATASET_PARTS:
        import zipfile
        staging = Path("/content/waste30-unpack")
        staging.mkdir(exist_ok=True)
        archives = [DATASET_ZIP] if DATASET_ZIP.is_file() else DATASET_PARTS
        for archive_path in archives:
            with zipfile.ZipFile(archive_path) as archive:
                for item in archive.infolist():
                    target = (staging / item.filename).resolve()
                    if not target.is_relative_to(staging.resolve()):
                        raise ValueError("Unsafe archive member")
                archive.extractall(staging)
        manifests = list(staging.rglob("manifest.csv"))
        if len(manifests) != 1:
            raise RuntimeError("Archive must contain exactly one manifest.csv")
        shutil.copytree(manifests[0].parent, local_data, dirs_exist_ok=True)
    else:
        raise FileNotFoundError(f"Place the packaged dataset at {DATASET_DIR} or {DATASET_ZIP} (or part*.zip)")

import csv
with (local_data / "manifest.csv").open(encoding="utf-8") as stream:
    packaged_rows = list(csv.DictReader(stream))
assert len(packaged_rows) == 10448 and all(row["root"] == "package" for row in packaged_rows)
assert all((local_data / row["path"]).is_file() for row in packaged_rows), "Dataset upload is incomplete"

os.environ.update(WASTE30_MANIFEST=str(local_data / "manifest.csv"),
    WASTE30_MODELS="resnet50", WASTE30_ARCH="", WASTE30_SEEDS="777", WASTE30_STAGE="benchmark",
    WASTE30_SCHEDULE="cosine", WASTE30_SAM="0", WASTE30_MIX="0", WASTE30_SMOKE="0",
    WASTE30_LR="1e-3", WASTE30_WD="0.05")
os.environ.pop("WASTE30_DROP_PATH", None)
os.environ.pop("WASTE30_ALISTAIRKING", None)
_synced = {}


def sync_outputs():
    # Copy only changed files; replace via a temporary destination on the same Drive mount.
    for source in out.iterdir():
        if not source.is_file() or source.suffix == ".tmp":
            continue
        signature = (source.stat().st_mtime_ns, source.stat().st_size)
        if _synced.get(source.name) == signature:
            continue
        temporary = SAVE_DIR / (source.name + ".sync-tmp")
        shutil.copy2(source, temporary)
        temporary.replace(SAVE_DIR / source.name)
        _synced[source.name] = signature
'''

replace_cell(1, 'out.mkdir(parents=True, exist_ok=True)',
             'out = Path("/content/waste30-runs/cosine100-seed777")\nout.mkdir(parents=True, exist_ok=True)\n'
             '(out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")')
replace_cell(5, 'print("Split fingerprint (val/test):", fingerprint)',
             'assert fingerprint == "66e614e382c1", ("Split mismatch", fingerprint)\n'
             'assert {k: len(v) for k, v in splits.items()} == {"train": 8071, "val": 1193, "test": 1181}\n'
             'sync_outputs()\nprint("Split fingerprint (val/test):", fingerprint)')
replace_cell(8, 'workers = min(8, os.cpu_count() or 1) if kaggle else 0',
             'workers = 4  # Match original Kaggle run (4 CPUs/workers), including augmentation RNG streams.')
normalization_check = ('\nassert np.allclose(MEAN, ' + repr(REFERENCE["mean"]) + ', atol=1e-7, rtol=0)\n'
                       'assert np.allclose(STD, ' + repr(REFERENCE["std"]) + ', atol=1e-7, rtol=0)\n')
nb["cells"][8]["source"] += normalization_check.splitlines(keepends=True)
replace_cell(12, '        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:',
             '        sync_outputs()  # History and best EMA survive runtime teardown.\n'
             '        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:')
replace_cell(13, '    gpus=n_gpus, smoke=SMOKE,',
             '    gpus=n_gpus, smoke=SMOKE, platform="colab", environment=environment,')
replace_cell(13, 'results, histories, matrices, predictions = [], [], {}, {}',
             'assert EPOCHS == PATIENCE == 100 and TRAIN_SEEDS == (777,) and not ARCH\n'
             'assert SCHEDULE == "cosine" and not SAM and not MIX and BATCH_SIZE == 128\n'
             'sync_outputs()\nresults, histories, matrices, predictions = [], [], {}, {}')
replace_cell(13, '        write_csv(out / "history.csv", histories)',
             '        write_csv(out / "history.csv", histories)\n        sync_outputs()')

finish = '''sync_outputs()
history_path = SAVE_DIR / "history-resnet50-seed777.csv"
with history_path.open() as stream:
    saved_history = list(csv.DictReader(stream))
assert len(saved_history) == 100 and int(saved_history[-1]["epoch"]) == 100
required = ["results.csv", "run-config.json", "split.csv", "history-resnet50-seed777.csv",
            "predictions-resnet50-seed777.csv", "resnet50-seed777.pt", "environment.json"]
assert all((SAVE_DIR / name).is_file() for name in required)
completion = dict(model="resnet50", seed=777, epochs=100, split_fingerprint=fingerprint,
                  files=required, best_epoch=results[0]["best_epoch"])
(out / "COMPLETE.json").write_text(json.dumps(completion, indent=2), encoding="utf-8")
sync_outputs()
archive = shutil.make_archive("/content/cosine100-seed777-colab", "zip", out)
shutil.copy2(archive, SAVE_DIR.parent / "cosine100-seed777-colab.zip")
print("COMPLETE — files persisted to", SAVE_DIR)
'''

def cell(kind, source):
    result = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


nb["cells"][0] = cell("markdown", """# WasteWise-30 — Colab: ResNet-50 cosine100 seed777

Only this run is missing; Mixup/SAM and two-phase seed777 are already complete.
Choose GPU runtime. Put the packaged dataset in `MyDrive/WasteWise-30/waste30-clean/`
or `MyDrive/WasteWise-30/waste30-clean.zip`, then Run all and authorize Drive mounting.
The two `waste30-clean.part*.zip` archives in that folder are also supported.
Outputs sync to Drive after each epoch and each completed seed; checkpoint is best EMA.
No automatic resume: a partial run must not be mistaken for a complete 100-epoch result.
Actual Colab library/GPU versions are logged; historical Kaggle package versions were not recorded.
""")
nb["cells"].insert(1, cell("code", setup))
nb["cells"].append(cell("code", finish))
for index, entry in enumerate(nb["cells"]):
    entry["id"] = f"waste30-colab-{index:02}"
    if entry["cell_type"] == "code":
        compile("".join(entry["source"]), f"colab-cell-{index}", "exec")
        entry.update(outputs=[], execution_count=None)
nb["metadata"].pop("kaggle", None)
nb["metadata"].update(accelerator="GPU", colab=dict(name="waste30-cosine100-seed777.ipynb"))
destination = ROOT / "colab/waste30-cosine100-seed777.ipynb"
destination.parent.mkdir(exist_ok=True)
destination.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(destination)
