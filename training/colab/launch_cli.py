"""Run the authorized seed and preserve consistent snapshots locally and on Drive.

Uses the installed Colab CLI login; credentials never enter the remote VM or logs.
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from colab_cli.auth import get_credentials

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
SESSION = "waste30-r50-cos100-s777"
LOCAL = ROOT / "runs/colab-cosine100-seed777"
LOCAL.mkdir(parents=True, exist_ok=True)
STATE = ROOT / "handoff/colab-cli-run.json"
state = dict(session=SESSION, status="preparing", pid=os.getpid(), local_dir=str(LOCAL))


def record(**changes):
    state.update(changes, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(STATE)
    print(json.dumps(changes), flush=True)


def cli(*args, timeout=900):
    result = subprocess.run([sys.executable, str(FOLDER / "cli_adapter.py"), *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        # Keep raw CLI diagnostics local; no credentials are printed by this controller.
        with (LOCAL / "transfer-errors.log").open("a", encoding="utf-8") as stream:
            stream.write(result.stdout + result.stderr)
        raise RuntimeError(f"Colab {args[0]} failed; see transfer-errors.log")
    return result.stdout


def drive_upload(http, path, parent, file_id=None):
    size = path.stat().st_size
    endpoint = "https://www.googleapis.com/upload/drive/v3/files" + (f"/{file_id}" if file_id else "")
    metadata = {} if file_id else dict(name=path.name, parents=[parent])
    response = http.request("PATCH" if file_id else "POST", endpoint,
        params=dict(uploadType="resumable", fields="id,name,size,md5Checksum,webViewLink"), json=metadata,
        headers={"X-Upload-Content-Type": "application/zip", "X-Upload-Content-Length": str(size)}, timeout=120)
    response.raise_for_status()
    location = response.headers["Location"]
    offset = 0
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            response = http.put(location, data=chunk, headers={"Content-Length": str(len(chunk)),
                "Content-Range": f"bytes {offset}-{offset + len(chunk) - 1}/{size}"}, timeout=(300, 600))
            if response.status_code not in (200, 201, 308):
                response.raise_for_status()
            offset += len(chunk)
    result = response.json()
    assert int(result["size"]) == size
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == result["md5Checksum"]
    return result


def build_remote(parts):
    notebook = json.loads((ROOT / "training/kernels/baseline-s777/nb.ipynb").read_text(encoding="utf-8"))
    setup = '''import csv, hashlib, json, os, platform, shutil, time, zipfile
from pathlib import Path
import importlib.metadata
import torch, torchvision
os.environ.update(WASTE30_MODELS="resnet50", WASTE30_ARCH="", WASTE30_SEEDS="777",
    WASTE30_STAGE="benchmark", WASTE30_SCHEDULE="cosine", WASTE30_SAM="0", WASTE30_MIX="0",
    WASTE30_SMOKE="0", WASTE30_LR="1e-3", WASTE30_WD="0.05")
os.environ.pop("WASTE30_DROP_PATH", None)
assert torch.cuda.is_available()
data_root = Path("/content/waste30-clean")
data_root.mkdir(exist_ok=True)
for part in PARTS:
    path = Path("/content") / part["name"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == part["md5"], part["name"]
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            assert (data_root / info.filename).resolve().is_relative_to(data_root.resolve())
        archive.extractall(data_root)
with (data_root / "manifest.csv").open(encoding="utf-8") as stream:
    manifest_rows = list(csv.DictReader(stream))
assert len(manifest_rows) == 10448
assert all((data_root / row["path"]).is_file() for row in manifest_rows)
os.environ["WASTE30_MANIFEST"] = str(data_root / "manifest.csv")
environment = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for package in ("numpy", "pillow", "scipy", "matplotlib"):
    environment[package] = importlib.metadata.version(package)
print("ENVIRONMENT", json.dumps(environment), flush=True)
_backup_epoch = 0

def publish_backup(epoch, done=False):
    global _backup_epoch
    progress = dict(epoch=epoch, backup_epoch=_backup_epoch, done=done, timestamp=time.time())
    if epoch == 1 or epoch % 5 == 0 or done:
        _backup_epoch = epoch
        progress["backup_epoch"] = epoch
        (out / "snapshot.json").write_text(json.dumps(progress))
        archive = shutil.make_archive("/content/waste30-backup-next", "zip", out)
        Path(archive).replace("/content/waste30-backup.zip")
    temporary = Path("/content/waste30-progress.tmp")
    temporary.write_text(json.dumps(progress))
    temporary.replace("/content/waste30-progress.json")
'''
    code = "PARTS = " + repr(parts) + "\n" + setup
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if index == 1:
            source = source.replace('out.mkdir(parents=True, exist_ok=True)',
                'out = Path("/content/waste30-runs/cosine100-seed777")\nout.mkdir(parents=True, exist_ok=True)\n'
                '(out / "environment.json").write_text(json.dumps(environment, indent=2))')
        if index == 5:
            source += '\nassert fingerprint == "66e614e382c1"\nassert {k: len(v) for k,v in splits.items()} == {"train":8071,"val":1193,"test":1181}\n'
        if index == 8:
            source = source.replace('workers = min(8, os.cpu_count() or 1) if kaggle else 0', 'workers = 4')
            reference = json.loads((ROOT / "results/upgrade-resnet50/cosine100-seed42-123/run-config.json").read_text())
            source += f'\nassert np.allclose(MEAN, {reference["mean"]!r}, atol=1e-7, rtol=0)\n'
            source += f'assert np.allclose(STD, {reference["std"]!r}, atol=1e-7, rtol=0)\n'
        if index == 12:
            source = source.replace('        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:',
                '        publish_backup(epoch)\n        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:')
        if index == 13:
            source = source.replace('    gpus=n_gpus, smoke=SMOKE,', '    gpus=n_gpus, smoke=SMOKE, platform="colab-cli", environment=environment,')
            source = 'assert EPOCHS == PATIENCE == 100 and TRAIN_SEEDS == (777,) and not ARCH\n' + source
        code += f'\n# Notebook cell {index}\n' + source + "\n"
    code += '''
with (out / "history-resnet50-seed777.csv").open() as stream:
    complete_history = list(csv.DictReader(stream))
assert len(complete_history) == 100 and int(complete_history[-1]["epoch"]) == 100
assert (out / "results.csv").exists() and (out / "predictions-resnet50-seed777.csv").exists()
(out / "COMPLETE.json").write_text(json.dumps(dict(seed=777, epochs=100, fingerprint=fingerprint)))
publish_backup(100, done=True)
print("WASTE30_RUN_COMPLETE", flush=True)
'''
    compile(code, "run_seed777.py", "exec")
    path = FOLDER / "run_seed777.py"
    path.write_text(code, encoding="utf-8")
    return path


def main():
    record(status="checking_drive")
    http = get_credentials()
    response = http.post("https://www.googleapis.com/drive/v3/files",
        params=dict(fields="id,name,webViewLink"),
        json=dict(name="WasteWise-30 seed777 CLI results", mimeType="application/vnd.google-apps.folder"), timeout=120)
    if response.ok:
        folder = response.json()
    else:
        folder = None
        record(drive_auto_backup="unavailable; local snapshots enabled", drive_http_status=response.status_code)
    record(drive_folder=folder, status="uploading_dataset")
    parts = json.loads((ROOT / "handoff/colab-upload-parts.json").read_text())
    def upload(part):
        cli("upload", "-s", SESSION, part["path"], "/content/" + part["name"])
        return part["name"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for name in pool.map(upload, parts):
            record(last_uploaded=name)
    script = build_remote(parts)
    log = (LOCAL / "train.log").open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, str(FOLDER / "cli_adapter.py"), "exec", "-s", SESSION,
        "--timeout", "0", "-f", str(script)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    record(status="training_starting", cli_pid=process.pid, train_log=str(LOCAL / "train.log"))
    last_snapshot, drive_file = None, None
    while True:
        try:
            cli("download", "-s", SESSION, "/content/waste30-progress.json", str(LOCAL / "progress.json"), timeout=120)
            progress = json.loads((LOCAL / "progress.json").read_text())
            record(status="training", progress=progress)
            signature = (progress["backup_epoch"], progress["done"])
            if progress["backup_epoch"] and signature != last_snapshot:
                archive = LOCAL / "cosine100-seed777-colab.zip"
                cli("download", "-s", SESSION, "/content/waste30-backup.zip", str(archive))
                with zipfile.ZipFile(archive) as z:
                    assert z.testzip() is None
                    assert all((LOCAL / item.filename).resolve().is_relative_to(LOCAL.resolve()) for item in z.infolist())
                    z.extractall(LOCAL)
                if folder:
                    uploaded = drive_upload(http, archive, folder["id"], drive_file)
                    drive_file = uploaded["id"]
                    record(drive_backup=uploaded)
                last_snapshot = signature
                record(last_backup_epoch=progress["backup_epoch"], local_backup=str(archive))
            if progress["done"]:
                assert (LOCAL / "COMPLETE.json").exists()
                cli("stop", "-s", SESSION)
                record(status="completed", gpu_released=True)
                break
        except Exception as error:
            record(last_error=type(error).__name__ + ": " + str(error).split("?")[0][:250])
        if process.poll() is not None:
            # A lost websocket does not prove the remote kernel stopped; do not replay/kill training.
            record(status="cli_disconnected_check_remote", exit_code=process.returncode)
            if process.returncode != 0:
                break
        time.sleep(60)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        record(status="failed_before_training", error=type(error).__name__ + ": " + str(error).split("?")[0][:250])
        cli("stop", "-s", SESSION)
        raise
