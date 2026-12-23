"""Owned Colab sessions, bounded retries, per-seed backups; no Drive credentials.

Preflight: clean-env/python batch.py --smoke
Supervisor: colab-cli/python batch.py --launch (start detached on Windows).
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLI_PYTHON = Path("C:/Users/ADMIN/AppData/Roaming/uv/tools/google-colab-cli/Scripts/python.exe")
JOBS = {
    "w30-batch-r50-wd01": dict(model="resnet50", wd=0.1, hours=6),
    "w30-batch-r18-wd01": dict(model="resnet18", wd=0.1, hours=3),
    "w30-batch-r34-wd01": dict(model="resnet34", wd=0.1, hours=6),
}
SEEDS = [42, 123, 777]
HANDOFF = ROOT / "handoff"
CENTRAL = HANDOFF / "colab-batch-state.json"
REPORT = HANDOFF / "colab-batch-report.md"


def save_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def redact(text):
    text = re.sub(r"(?i)([?&](?:colab-runtime-proxy-token|token|access_token|refresh_token)=)[^&\s'\"]+", r"\1<REDACTED>", text)
    return re.sub(r"(?i)Bearer\s+[^\s'\"]+", "Bearer <REDACTED>", text)


def kill_cli(process):
    if process and process.poll() is None:
        # Only the local command process tree created by this worker.
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
        else:
            process.kill()


def cli(*args, timeout=180):
    if args[0] != "usage":
        assert "-s" in args and args[args.index("-s") + 1] in JOBS
    process = subprocess.Popen([str(CLI_PYTHON), "-X", "utf8", str(HERE / "cli_adapter.py"), *args],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    try:
        output, _ = process.communicate(timeout=max(1, timeout))
    except subprocess.TimeoutExpired:
        kill_cli(process)
        raise TimeoutError(f"CLI {args[0]} exceeded {timeout:.0f}s") from None
    return process.returncode, redact(output)


def usage():
    code, text = cli("usage", timeout=90)
    match = re.search(r"Current balance:\s*([\d.]+)", text)
    return dict(balance=float(match[1]) if match else None, output=text.strip(), exit_code=code)


def pending_seeds(completed):
    return [seed for seed in SEEDS if str(seed) not in completed]


def model_cells(name, seeds):
    job = JOBS[name]
    nb = json.loads((ROOT / job.get('notebook', "training/waste30-clean-resnet.ipynb")).read_text(encoding="utf-8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    config = cells[1]
    assert config.count("EPOCHS = 80\n") == 1 and config.count("PATIENCE = 20 ") == 1
    config = config.replace("EPOCHS = 80\n", "EPOCHS = 100\n")
    labels_mode = int(job.get("labels", 30))
    arch = str(job.get("arch", ""))
    expected_arch = sorted(a.strip() for a in arch.split(",") if a.strip())
    schedule = job.get("schedule", "cosine")
    sam = int(job.get("sam", 0))
    mix = int(job.get("mix", 0))
    env = dict(WASTE30_MODELS=job["model"], WASTE30_SEEDS=",".join(map(str, seeds)), WASTE30_ARCH=arch,
               WASTE30_STAGE="benchmark", WASTE30_LR="1e-3", WASTE30_WD=str(job["wd"]),
               WASTE30_SCHEDULE=schedule, WASTE30_SAM=str(sam), WASTE30_MIX=str(mix), WASTE30_SMOKE="0",
               WASTE30_LABELS=str(labels_mode),
               WASTE30_TRAIN_SOURCES=job.get('train_sources', 'full'),
               WASTE30_TRAIN_FRACTION=str(job.get('train_fraction', 1.0)),
               WASTE30_HIER=str(int(job.get('hier', False))),
               WASTE30_HIER_LAMBDA=str(job.get('hier_lambda', 0.5)),
               WASTE30_GROUP6_EXTRA=str(int(job.get('group6_extra', False))))
    if job.get("v2_manifest"):
        env["WASTE30_V2_MANIFEST"] = str(job["v2_manifest"])
    defaults = "os.environ.update(" + repr(env) + ")\nos.environ.pop('WASTE30_DROP_PATH', None)\n"
    config = config.replace("MANIFEST_PATH =", defaults + "MANIFEST_PATH =", 1)
    out_suffix = "-cos100-es20" if schedule == "cosine" else "-tp80"
    config = config.replace('out.mkdir(parents=True, exist_ok=True)',
        f'out = Path("/content/w30-output") / (out.name + {out_suffix!r})\n'
        'out.mkdir(parents=True, exist_ok=True)\n'
        '(out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")')
    cells[1] = config
    cells[5] += '\nassert fingerprint == "66e614e382c1"\nassert {k:len(v) for k,v in splits.items()} == {"train":8071,"val":1193,"test":1181}\n'
    reference = json.loads((ROOT / "results/upgrade-resnet50/cosine100-seed42-123/run-config.json").read_text(encoding="utf-8"))
    cells[8] = cells[8].replace('workers = min(8, os.cpu_count() or 1) if kaggle else 0', 'workers = 4')
    if labels_mode == 15:
        expected_train = job.get('train_images')
        cells[8] += '\nassert len(classes) == 15 and fingerprint == "66e614e382c1"\nassert len(splits["val"]) == 1193 and len(splits["test"]) == 1181\nassert np.all(np.isfinite(MEAN)) and np.all(np.isfinite(STD))\n'
        if expected_train is not None:
            cells[8] += f'assert len(splits["train"]) == {expected_train}\n'
    else:
        cells[8] += f'\nassert np.allclose(MEAN, {reference["mean"]!r}, atol=1e-7, rtol=0)\nassert np.allclose(STD, {reference["std"]!r}, atol=1e-7, rtol=0)\n'
    if 'train_sources' in job and labels_mode == 30:
        cells[8] += f'\nassert len(variant_train({job["model"]!r})) == {job["train_images"]}\n'
    if 'selected_sha256' in job:
        cells[8] += (f'\nassert hashlib.sha256("\\n".join(sorted(records[i]["rel"] for i in variant_train({job["model"]!r}))).encode()).hexdigest() == {job["selected_sha256"]!r}\n')
    fit = cells[12]
    assert fit.count('    set_seed(seed)\n') == 1
    fit = fit.replace('    set_seed(seed)\n', '    set_seed(seed)\n    publish(seed, 0)\n')
    marker = '        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:'
    assert fit.count(marker) == 1
    cells[12] = fit.replace(marker, '        publish(seed, epoch, snapshot=(epoch == 1 or epoch % 5 == 0))\n' + marker)
    cells[13] = (f'assert EPOCHS == 100 and PATIENCE == 20 and not SMOKE and sorted(ARCH) == {expected_arch!r}\n'
                 f'assert SCHEDULE == {schedule!r} and SAM == {bool(sam)!r} and MIX == {bool(mix)!r} and BATCH_SIZE == 128\n'
                 f'assert NUM_CLASSES == {labels_mode}\n' + cells[13])
    cells[13] = cells[13].replace('    gpus=n_gpus, smoke=SMOKE,',
        '    gpus=n_gpus, smoke=SMOKE, patience=PATIENCE, platform="colab-batch", environment=environment,')
    marker = '        write_csv(out / "history.csv", histories)\n'
    assert cells[13].count(marker) == 1
    cells[13] = cells[13].replace(marker, marker + '        publish(seed, history[-1]["epoch"], seed_done=True)\n')
    for index, source in cells.items():
        compile(source, f"{name}:cell{index}", "exec")
    return cells


BOOTSTRAP = '''import csv,hashlib,importlib.metadata,json,os,platform,sys,time,traceback,zipfile
from pathlib import Path
import torch,torchvision
assert torch.cuda.is_available()
data_root=Path('/content/waste30-clean'); data_root.mkdir(exist_ok=True)
for part in PARTS:
    path=Path('/content')/part['name']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'md5').hexdigest()==part['md5'],part['name']
    with zipfile.ZipFile(path) as z:
        assert all((data_root/i.filename).resolve().is_relative_to(data_root.resolve()) for i in z.infolist())
        z.extractall(data_root)
with (data_root/'manifest.csv').open(encoding='utf-8') as stream:
    packaged=list(csv.DictReader(stream))
assert len(packaged)==10448 and all((data_root/r['path']).is_file() for r in packaged)
os.environ['WASTE30_MANIFEST']=str(data_root/'manifest.csv')
environment=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
    cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
for package in ('numpy','pillow','scipy','matplotlib'):
    environment[package]=importlib.metadata.version(package)
print('ENVIRONMENT',json.dumps(environment),flush=True)
completed=[]
last_snapshot=None

def publish(seed,epoch,snapshot=False,seed_done=False,done=False,error=None):
    global last_snapshot
    metadata=dict(seed=seed,epoch=epoch,seed_complete=seed_done,done=done,error=error,timestamp=time.time(),completed_seeds=list(completed))
    if seed_done and seed not in completed:
        completed.append(seed)
    metadata['completed_seeds']=list(completed)
    if snapshot or seed_done or done:
        target=('/content/w30-final.zip' if done else f'/content/w30-seed{seed}.zip' if seed_done else '/content/w30-current.zip')
        temp=Path(target+'.pending')
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in out.iterdir():
                if not path.is_file() or path.suffix in ('.tmp','.pending'):
                    continue
                if path.suffix=='.pt' and (done or path.name!=f'{MODELS[0]}-seed{seed}.pt'):
                    continue
                z.write(path,path.name)
            z.writestr('SNAPSHOT.json',json.dumps(metadata))
        temp.replace(target)
        if not seed_done and not done:
            last_snapshot=dict(seed=seed,epoch=epoch)
    metadata['snapshot']=last_snapshot
    temp=Path('/content/w30-progress.pending')
    temp.write_text(json.dumps(metadata), encoding="utf-8"); temp.replace('/content/w30-progress.json')
'''


def build_script(name, seeds, attempt, parts):
    cells = model_cells(name, seeds)
    source = "PARTS=" + repr([{k: p[k] for k in ("name", "md5")} for p in parts]) + "\n" + BOOTSTRAP
    source += "\ntry:\n"
    for index, code in cells.items():
        source += f"    exec(compile({code!r}, 'notebook-cell-{index}', 'exec'), globals())\n"
    source += "    publish(None, 0, done=True)\n    print('W30_BATCH_ATTEMPT_COMPLETE',flush=True)\n"
    source += "except BaseException as error:\n    if 'out' in globals():\n        publish(globals().get('seed'),0,error=type(error).__name__+': '+str(error)[:300])\n    raise\n"
    compile(source, name, "exec")
    folder = HERE / "generated"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}-a{attempt}.py"
    path.write_text(source, encoding="utf-8")
    return path


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def validate_seed(folder, model, seed, job=None):
    config = json.loads((folder / "run-config.json").read_text(encoding="utf-8"))
    expected_arch = sorted(a.strip() for a in str((job or {}).get("arch", "")).split(",") if a.strip())
    expected_sam = bool(int((job or {}).get("sam", 0)))
    expected_mix = bool(int((job or {}).get("mix", 0)))
    expected_schedule = (job or {}).get("schedule", "cosine")
    assert config["epochs"] == 100 and config["patience"] == 20 and not config["smoke"]
    assert config["split_fingerprint"] == "66e614e382c1"
    assert sorted(config.get("arch", [])) == expected_arch
    assert bool(config["sam"]) == expected_sam and bool(config["mix"]) == expected_mix
    assert config["weight_decay"] == 0.1 and config["label_smoothing"] == 0.1
    assert config["learning_rate"] == 1e-3 and config["batch_size"] == 128
    assert config["warmup_epochs"] == 5 and config["ema_decay"] == 0.998
    rows = list(csv.DictReader((folder / "results.csv").open(encoding="utf-8")))
    row = next(r for r in rows if r["model"] == model and int(r["seed"]) == seed)
    history = list(csv.DictReader((folder / f"history-{model}-seed{seed}.csv").open(encoding="utf-8")))
    stop, best = int(history[-1]["epoch"]), int(row["best_epoch"])
    assert [int(r["epoch"]) for r in history] == list(range(1, stop + 1))
    if expected_schedule == "two_phase":
        total_ep = sum(config.get("phase_epochs", (20, 60)))
        assert stop == total_ep and 1 <= best <= stop
    else:
        assert 1 <= best <= stop <= 100 and (stop == 100 or stop - best >= 20)
    assert (folder / f"{model}-seed{seed}.pt").stat().st_size > 1_000_000
    assert len(list(csv.DictReader((folder / f"predictions-{model}-seed{seed}.csv").open(encoding="utf-8")))) == 1181
    return dict(row=row, epoch_stop=stop, source_dir=str(folder))


def worker(name):
    assert name in JOBS and name.startswith("w30-batch-")
    job = JOBS[name]
    def verify_seed(folder, seed):
        custom = bool(job.get('arch') or job.get('schedule', 'cosine') != 'cosine' or job.get('sam') or job.get('mix'))
        item = validate_seed(folder, job['model'], seed, job=job) if custom else validate_seed(folder, job['model'], seed)
        if 'train_sources' in job:
            config = json.loads((folder / 'run-config.json').read_text(encoding='utf-8'))
            assert config['train_sources'] == job['train_sources']
            assert int(item['row']['train_images']) == job['train_images']
        if 'train_fraction' in job or 'hier' in job:
            config = json.loads((folder / 'run-config.json').read_text(encoding='utf-8'))
            assert config['train_fraction'] == job.get('train_fraction', 1.0)
            assert config['hier'] == job.get('hier', False)
            assert config['active_subset_seed'] == seed
            if job.get('hier'):
                assert config['hier_lambda'] == job['hier_lambda']
                assert config['class_groups'] == job['class_groups']
                assert 'test_group_accuracy' in item['row']
            selected = list(csv.DictReader((folder / 'selected-train.csv').open(encoding='utf-8')))
            assert len(selected) == job['train_images']
            assert hashlib.sha256('\n'.join(sorted(r['path'] for r in selected)).encode()).hexdigest() == job['selected_sha256']
        if job.get('group6'):
            config = json.loads((folder/'run-config.json').read_text(encoding='utf-8'))
            assert config['group6'] and config['group6_extra'] == job['group6_extra']
            assert config['group6_mapping'] == job['group6_mapping'] and len(config['classes']) == 6
            assert config['frozen_split_sizes'] == {'train':8071,'val':1193,'test':1181}
            assert int(item['row']['steps_per_epoch']) == job['train_images']//128
            assert int(item['row']['parameters']) == 23520326
            assert config['extra_images'] == (4827 if job['group6_extra'] else 0)
            assert config['extra_manifest_sha256'] == job['extra_manifest_sha256']
            for label in config['classes']:assert 'test_f1_'+label in item['row'] and 'val_f1_'+label in item['row']
        if job.get('labels', 30) == 15:
            config = json.loads((folder / 'run-config.json').read_text(encoding='utf-8'))
            assert config['labels_mode'] == 15 and len(config['classes']) == 15
            if 'train_images' in job:
                assert int(item['row']['train_images']) == job['train_images']
        return item
    local = Path(job.get('artifact_dir', ROOT / "runs" / ("colab-" + name)))
    local.mkdir(parents=True, exist_ok=True)
    state_path = HANDOFF / (name.replace("w30-", "colab-") + ".json")
    state = dict(name=name, **job, status="preparing", pid=os.getpid(), completed_seeds={},
                 owned=False, stopped=False, errors=[], local_dir=str(local))
    old = {}
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        for seed, item in old.get("completed_seeds", {}).items():
            state["completed_seeds"][seed] = verify_seed(Path(item["source_dir"]), int(seed))

    def record(**changes):
        state.update(changes, updated=time.time())
        save_json(state_path, state)

    def stop_owned():
        if state["owned"]:
            for _ in range(3):
                code, output = cli("stop", "-s", name, timeout=90)
                check, status = cli("status", "-s", name, timeout=45)
                if "not found" in status.lower() or "no active" in status.lower():
                    record(stopped=True, owned=False)
                    return
                time.sleep(3)
            record(stop_failed=True)

    parts = json.loads((HANDOFF / "colab-upload-parts.json").read_text(encoding="utf-8"))
    parts += job.get('extra_parts', [])
    deadline = None
    process = None

    def download(remote, path, limit=600):
        budget = min(limit, max(1, deadline - time.monotonic()))
        code, output = cli("download", "-s", name, remote, str(path), timeout=budget)
        if code:
            raise RuntimeError(output[-500:])

    def unpack(archive, folder):
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert all((folder / p.filename).resolve().is_relative_to(folder.resolve()) for p in z.infolist())
            z.extractall(folder)

    # Preserve all previous attempts, including the directories referenced by completed seeds.
    prior = [int(p.name.split('-')[1]) for p in local.glob('attempt-*')
             if p.name.split('-')[1].isdigit()]
    attempt_base = max(prior, default=-1) + 1
    if job.get('patient_infrastructure'):
        attempt_base=max(attempt_base,int(old.get('attempt',-1))+1)
    retry=0
    while retry < 2:
        attempt = attempt_base
        attempt_base += 1
        training_started=False
        retry_infrastructure=False
        if job.get('patient_infrastructure'):
            deadline=None
        remaining = pending_seeds(state["completed_seeds"])
        if not remaining:
            record(status="completed", stopped=True)
            return
        record(attempt=attempt, remaining_seeds=remaining, status="allocating")
        output_dir = local / f"attempt-{attempt}" / f"cos100-es20-wd-{job['wd']}"
        last_snapshot = None
        queue_end = None if job.get('patient_infrastructure') else time.monotonic() + 6 * 3600
        try:
            code, output = cli("status", "-s", name, timeout=60)
            if code == 0:
                raise RuntimeError("Named session already exists; refusing to adopt a session not created by this worker")
            if "not found" not in output.lower() and "no active" not in output.lower():
                raise RuntimeError("Cannot establish that the named session is absent")
            while True:
                if deadline and time.monotonic() >= deadline:
                    raise TimeoutError("Session safety budget expired before retry allocation")
                code, output = cli("new", "-s", name, "--gpu", "T4", timeout=180)
                if code == 0:
                    record(owned=True, stopped=False, status="uploading", allocated_at=time.time(), last_error=None)
                    if deadline is None:
                        deadline = time.monotonic() + job["hours"] * 3600
                        record(deadline_at=time.time() + job["hours"] * 3600)
                    break
                if queue_end is not None and time.monotonic() >= queue_end:
                    raise TimeoutError("Could not allocate T4 within 6h queue budget")
                if not re.search(r"quota|limit|too many|maximum|unavailable|resource|allocation refused|429|400", output, re.I):
                    raise RuntimeError("T4 allocation failed: " + output[-500:])
                # Resource quotas can limit parallel T4s: queue without touching another session.
                record(status="queued_for_t4", last_error=output[-500:])
                time.sleep(180)
            def upload(part):
                budget = min(900, max(1, deadline - time.monotonic()))
                for upload_retry in range(job.get('upload_attempts',2)):
                    code, output = cli("upload", "-s", name, part["path"], "/content/" + part["name"], timeout=budget)
                    if code == 0:
                        return part["name"]
                    if upload_retry+1 < job.get('upload_attempts',2):
                        time.sleep(min(120,10*2**upload_retry))
                raise RuntimeError("Dataset upload failed: " + output[-300:])
            with concurrent.futures.ThreadPoolExecutor(max_workers=job.get('upload_workers',2)) as pool:
                for part in pool.map(upload, parts):
                    record(uploaded_part=part)
            script = build_script(name, remaining, attempt, parts)
            log_path = local / f"attempt-{attempt}-train.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen([str(CLI_PYTHON), "-X", "utf8", str(HERE / "cli_adapter.py"), "exec", "-s", name,
                    "--timeout", "0", "-f", str(script)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                training_started=True
                record(status="running", seed=remaining[0], epoch=0, cli_pid=process.pid, train_log=str(log_path))
                last_heartbeat = time.monotonic()
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Session wall-clock safety budget reached")
                    try:
                        progress_file = local / f"progress-a{attempt}.json"
                        download("/content/w30-progress.json", progress_file, 90)
                        progress = json.loads(progress_file.read_text(encoding="utf-8"))
                        record(seed=progress["seed"], epoch=progress["epoch"], progress=progress, last_error=None)
                        if time.time() - progress["timestamp"] < 600:
                            last_heartbeat = time.monotonic()
                        for seed in progress["completed_seeds"]:
                            if str(seed) in state["completed_seeds"]:
                                continue
                            archive = local / f"seed-{seed}-a{attempt}.zip"
                            download(f"/content/w30-seed{seed}.zip", archive)
                            unpack(archive, output_dir)
                            item = verify_seed(output_dir, seed)
                            state["completed_seeds"][str(seed)] = item
                            write_csv(local / "results.csv", [state["completed_seeds"][str(s)]["row"] for s in SEEDS if str(s) in state["completed_seeds"]])
                            record(completed_seeds=state["completed_seeds"])
                        snapshot = progress.get("snapshot")
                        signature = (snapshot["seed"], snapshot["epoch"]) if snapshot else None
                        if signature and signature != last_snapshot and str(signature[0]) not in state["completed_seeds"]:
                            archive = local / f"partial-a{attempt}.zip"
                            download("/content/w30-current.zip", archive)
                            unpack(archive, output_dir)
                            last_snapshot = signature
                            record(last_partial_snapshot=snapshot)
                        if progress["error"]:
                            raise ValueError("Remote Python error: " + progress["error"])
                        if progress["done"]:
                            archive = local / f"final-a{attempt}.zip"
                            download("/content/w30-final.zip", archive)
                            unpack(archive, output_dir)
                            assert not pending_seeds(state["completed_seeds"])
                            record(status="completed", epoch=None)
                            return
                    except ValueError:
                        raise
                    except Exception as error:
                        record(last_error=redact(str(error))[-500:])
                    if time.monotonic() - last_heartbeat > 900:
                        raise RuntimeError("No recent progress for 15 minutes")
                    if process.poll() is not None:
                        code, status = cli("status", "-s", name, timeout=60)
                        if "BUSY" not in status:
                            raise RuntimeError(f"Execution ended before final backup (exit {process.returncode}): {status[-200:]}")
                    time.sleep(30)
        except Exception as error:
            state["errors"].append(dict(attempt=attempt, message=redact(str(error))[-1000:], time=time.time()))
            retry_infrastructure=bool(job.get('patient_infrastructure') and not training_started and
                (str(error).startswith('Dataset upload failed:') or isinstance(error,TimeoutError)))
            record(status='retrying_infrastructure' if retry_infrastructure else "retrying" if retry == 0 else "failed")
            if not retry_infrastructure and (isinstance(error, TimeoutError) or (deadline and time.monotonic() >= deadline)):
                record(status="timed_out")
                return
        finally:
            stop_owned()
            kill_cli(process)
        if retry_infrastructure:
            record(status='waiting_infrastructure_retry',deadline_at=None)
            time.sleep(180)
            continue
        retry += 1
        if retry < 2:
            time.sleep(5)


def read_states():
    states = {}
    for name in JOBS:
        path = HANDOFF / (name.replace("w30-", "colab-") + ".json")
        if path.exists():
            states[name] = json.loads(path.read_text(encoding="utf-8"))
    return states


def report(states, before, after=None):
    lines = ["# Colab batch — cosine100 / early stop20", "", "| Session | Seed | Best | Stop | Val F1 % | Test acc % | Test F1 % | Train acc % | Phút |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in JOBS:
        for seed in SEEDS:
            item = states.get(name, {}).get("completed_seeds", {}).get(str(seed))
            if item:
                r = item["row"]
                lines.append(f"| {name} | {seed} | {r['best_epoch']} | {item['epoch_stop']} | {100*float(r['val_macro_f1']):.3f} | {100*float(r['test_accuracy']):.3f} | {100*float(r['test_macro_f1']):.3f} | {100*float(r['train_accuracy']):.3f} | {float(r['train_minutes']):.2f} |")
            else:
                lines.append(f"| {name} | {seed} | — | — | — | — | — | — | — |")
    lines += ["", f"Compute balance before: {before.get('balance')}; after: {(after or {}).get('balance')}."]
    if after and before.get("balance") is not None and after.get("balance") is not None:
        lines += [f"Account compute delta: {before['balance']-after['balance']:.2f} CU; includes other account activity, if any."]
    for name, s in states.items():
        lines += ["", f"- {name}: {s['status']}; stopped={s.get('stopped')}; attempt={s.get('attempt')}; errors={json.dumps(s.get('errors',[]),ensure_ascii=False)}", f"  Local files: {s['local_dir']}; per-attempt config/history/predictions/PNG/checkpoints and train log; root results.csv merges only validated complete seeds."]
    lines += ["", "Protocol: full data; ARCH empty; AdamW LR1e-3; WD0.1 for all3 (updated user instruction); label smoothing0.1; batch128; warmup5; max100; patience20; SAM/MIX off; EMA0.998; fp16. One T4 per session, workers4 to preserve prior Colab augmentation streams.", "Snapshots: first/every5 epochs; immutable archive after each seed; final metadata/PNG archive. Retry at most once, only seeds without a validated local completion record. Queue T4 allocation if resource limit prevents all3 at once. No other sessions stopped; no Drive credential propagation, no commit/push, no docs/results changes.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def supervise(resume=False):
    # A kernel mutex prevents duplicate controllers, including automatic logon restarts.
    mutex = None
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.CreateMutexW.restype = ctypes.c_void_p
        mutex = kernel.CreateMutexW(None, False, 'Local\\Waste30ColabBatchSupervisor')
        if not mutex:
            raise ctypes.WinError()
        if kernel.GetLastError() == 183:
            return
    else:
        kernel = None
    if resume and CENTRAL.exists() and json.loads(CENTRAL.read_text(encoding="utf-8")).get('status') == 'finished':
        if all(not pending_seeds(s.get('completed_seeds', {})) for s in read_states().values()) and len(read_states()) == len(JOBS):
            return
    if CENTRAL.exists():
        old = json.loads(CENTRAL.read_text(encoding="utf-8"))
        if old.get("status") == "running" and not resume:
            raise RuntimeError("A batch controller is already recorded as running; inspect it before starting another")
    # Resume only our recorded sessions. Remote work surviving a reboot has no local
    # monitor; stop it before restarting only seeds without validated completion.
    states = read_states()
    for name, s in states.items():
        for seed, item in s.get('completed_seeds', {}).items():
            validate_seed(Path(item['source_dir']), JOBS[name]['model'], int(seed))
        code, output = cli('status', '-s', name, timeout=90)
        if code == 0:
            if not s.get('owned'):
                raise RuntimeError('Existing session is not recorded as owned: ' + name)
            cli('stop', '-s', name, timeout=90)
            code, output = cli('status', '-s', name, timeout=90)
        if 'not found' not in output.lower() and 'no active' not in output.lower():
            raise RuntimeError('Cannot confirm old session is absent: ' + name)
        s.update(status='waiting_turn', owned=False, stopped=True, deadline_at=None,
                 pid=None, updated=time.time())
        save_json(HANDOFF / (name.replace('w30-', 'colab-') + '.json'), s)
    assert shutil.disk_usage(ROOT).free > 3_000_000_000, "Need >3GB free for snapshots; do not delete user files automatically"
    if kernel:
        # Process-scoped request; Windows releases it on exit. No power-plan changes.
        assert kernel.SetThreadExecutionState(0x80000001), 'Cannot request sleep prevention'
    before = usage()
    save_json(CENTRAL, dict(status="running", pid=os.getpid(), usage_before=before, sessions={}, updated=time.time()))
    processes = {}
    while True:
        states = read_states()
        # Start in priority order. Queue the next job only after the previous job
        # has a runtime (or ended), permitting parallelism when capacity allows.
        for name in JOBS:
            if name in processes:
                if processes[name].poll() is None and states.get(name, {}).get('status') not in ('running', 'uploading'):
                    break
                continue
            log = (HANDOFF / (name + '-controller.log')).open('a', encoding='utf-8')
            processes[name] = subprocess.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--job', name],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            break
        # Independent supervisor safety net for a stalled/crashed worker.
        for name, process in processes.items():
            s = states.get(name, {})
            expired = s.get("deadline_at") and time.time() > s["deadline_at"]
            crashed = process.poll() is not None
            if crashed and not s:
                s = dict(name=name, **JOBS[name], status="failed", owned=False, stopped=True,
                         completed_seeds={}, errors=[dict(message="Worker exited before writing state")],
                         local_dir=str(ROOT / "runs" / ("colab-" + name)))
                save_json(HANDOFF / (name.replace("w30-", "colab-") + ".json"), s)
            if (expired or crashed) and s.get("owned") and not s.get("stopped"):
                if expired:
                    kill_cli(process)
                try:
                    code, output = cli("stop", "-s", name, timeout=90)
                    check, status = cli("status", "-s", name, timeout=45)
                    absent = "not found" in status.lower() or "no active" in status.lower()
                    s.update(stopped=absent, owned=not absent,
                             status="timed_out" if expired else s.get("status", "failed"), updated=time.time())
                except Exception as error:
                    s.update(stop_error=redact(str(error))[-300:])
                save_json(HANDOFF / (name.replace("w30-", "colab-") + ".json"), s)
        states = read_states()
        finished = len(processes) == len(JOBS) and all(p.poll() is not None for p in processes.values()) and all(not s.get("owned") for s in states.values())
        after = usage() if finished else None
        save_json(CENTRAL, dict(status="finished" if finished else "running", pid=os.getpid(),
            usage_before=before, usage_after=after, sessions=states, updated=time.time(),
            sleep_prevention='process-scoped SetThreadExecutionState', resume_on_logon=True))
        report(states, before, after)
        if finished:
            if kernel:
                kernel.SetThreadExecutionState(0x80000000)
            return
        time.sleep(30)


def preflight(smoke=False):
    parts = json.loads((HANDOFF / "colab-upload-parts.json").read_text(encoding="utf-8"))
    for p in parts:
        with Path(p["path"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "md5").hexdigest() == p["md5"]
    for name, job in JOBS.items():
        build_script(name, SEEDS, 0, parts)
        assert pending_seeds({"42": {}}) == [123, 777]
        print(name, job["model"], SEEDS, "wd", job["wd"], "max100/patience20", "timeout", job["hours"], flush=True)
    if smoke:
        local_smoke()


def finish_after_current():
    """Leave the running supervisor untouched, then finish validated missing seeds."""
    marker = HANDOFF / 'colab-batch-followup.json'
    while True:
        central = json.loads(CENTRAL.read_text(encoding='utf-8'))
        states = read_states()
        save_json(marker, dict(status='waiting_for_current_batch', pid=os.getpid(), updated=time.time(),
            pending={name: pending_seeds(states.get(name, {}).get('completed_seeds', {})) for name in JOBS},
            budgets_hours={name: job['hours'] for name, job in JOBS.items()}))
        if central.get('status') == 'finished' and all(not s.get('owned') for s in states.values()):
            # The current supervisor writes its final state just before releasing its mutex.
            time.sleep(5)
            break
        time.sleep(30)
    save_json(marker, dict(status='starting_followup', pid=os.getpid(), updated=time.time()))
    supervise(resume=True)
    save_json(marker, dict(status='finished', pid=os.getpid(), updated=time.time()))


def local_smoke():
    # Exercise the notebook's actual fit/EMA/checkpoint path on one synthetic batch locally.
    import copy
    import math
    import random
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(4)
    reference = json.loads((ROOT / "results/upgrade-resnet50/cosine100-seed42-123/run-config.json").read_text(encoding="utf-8"))
    for name, job in JOBS.items():
        cells = model_cells(name, [42])
        out = ROOT / "runs/colab-batch-smoke" / name
        out.mkdir(parents=True, exist_ok=True)
        os.environ["WASTE30_SMOKE"] = "1"
        events = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        scope = dict(torch=torch,nn=nn,F=F,copy=copy,math=math,random=random,np=np,time=time,csv=csv,Path=Path,
            NUM_CLASSES=30,ARCH=frozenset(),ARCHS=(),DROP_PATH_MAX=.1,MODEL_DROP_PATH=None,FC_DROPOUT=.2,
            SMOKE=os.environ['WASTE30_SMOKE']=='1',SCHEDULE='cosine',SAM=False,MIX=False,WEIGHT_DECAY=job['wd'],
            LEARNING_RATE=1e-3,EMA_DECAY=.998,LABEL_SMOOTHING=.1,WARMUP_EPOCHS=5,EPOCHS=100,PATIENCE=20,
            PHASE1_EPOCHS=20,PHASE2_EPOCHS=60,SAM_LAST_EPOCHS=20,device=device,cuda=device.type=='cuda',n_gpus=1,
            out=out,MEAN=reference['mean'],STD=reference['std'],CROP_SIZE=224,fingerprint='local-synthetic-smoke',
            classes=reference['classes'],class_index={c:i for i,c in enumerate(reference['classes'])},
            domains=np.array(['default','real_world']),splits={'test':[0,1]},
            records=[{'rel':'smoke0'},{'rel':'smoke1'}],VARIANTS={job['model']:(job['model'],())},
            variant_train=lambda name:[0,1],class_weights=lambda indices:[1.]*30,
            publish=lambda *args,**kwargs:events.append((args,kwargs)))
        exec(cells[10],scope)
        exec(cells[12],scope)
        x=torch.randn(2,3,224,224); y=torch.tensor([0,1])
        data={key:[(x,y)] for key in ('train','train_eval','val','test')}
        row,_,_,history=scope['fit'](job['model'],42,data)
        assert len(history)==1 and np.isfinite(row['val_macro_f1']) and len(events)>=2
        assert (out/f"{job['model']}-seed42.pt").exists()
        print('SMOKE PASS',name,device,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',choices=JOBS)
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--after-current',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.after_current:
        finish_after_current()
    elif args.job:
        worker(args.job)
    elif args.launch:
        supervise(resume=args.resume)
    else:
        preflight(args.smoke)
