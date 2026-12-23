"""Run the submission notebook (training/waste15_se_resnext50_d.ipynb) end-to-end on ONE Colab T4 with papermill
and download the EXECUTED notebook (outputs, charts and tables embedded) plus results and checkpoints.

    clean-env/python training/colab/notebook_job.py            # runs in the foreground until finished
Session name starts with w30-batch- (our convention); the session is stopped when the job ends.
The PC must stay awake while it runs. If the session is lost the job has to start over (no resume).
"""
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch  # noqa: E402
import v2_jobs  # noqa: E402

ROOT = batch.ROOT
NAME = "w30-batch-nb-final"
NOTEBOOK = ROOT / "training" / "waste15_se_resnext50_d.ipynb"
LOCAL = ROOT / "handoff" / "nb-final"
FINAL_DIR = ROOT / "results" / "arch-15c-v2r3w" / "notebook-run"

REMOTE = '''
import hashlib, json, os, subprocess, sys, threading, time, zipfile
from pathlib import Path
PARTS = %(parts)s
data = Path('/content/waste30-clean'); data.mkdir(exist_ok=True)
for part in PARTS:
    path = Path('/content') / part['name']
    with path.open('rb') as s:
        assert hashlib.file_digest(s, 'md5').hexdigest() == part['md5'], part['name']
    with zipfile.ZipFile(path) as z:
        assert all((data / i.filename).resolve().is_relative_to(data.resolve()) for i in z.infolist())
        z.extractall(data)
assert (data / 'dataset_v2r3w_manifest.csv').is_file(), 'manifest missing'
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'papermill'])
subprocess.check_call([sys.executable, '-m', 'ipykernel', 'install', '--user', '--name', 'python3'])
work = Path('/content/nbrun'); work.mkdir(exist_ok=True)
env = dict(os.environ, WASTE30_DATA_ROOT=str(data), PYTHONUNBUFFERED='1')

def pack(target, with_models):
    tmp = Path(str(target) + '.pending')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in work.rglob('*'):
            if p.is_file() and (with_models == (p.suffix == '.pt')) and p.suffix != '.pending':
                z.write(p, p.relative_to(work).as_posix())
    tmp.replace(target)

stop = threading.Event()
def partial():
    while not stop.wait(900):
        try: pack('/content/nb-partial.zip', False)
        except Exception as e: print('partial pack failed', e, flush=True)
threading.Thread(target=partial, daemon=True).start()
code = subprocess.call([sys.executable, '-m', 'papermill', '/content/in.ipynb', str(work / 'executed.ipynb'),
                        '-k', 'python3', '--cwd', str(work), '--log-output', '--no-progress-bar'], env=env)
stop.set()
pack('/content/nb-final.zip', False)
pack('/content/nb-models.zip', True)
Path('/content/nb-exit.json').write_text(json.dumps(dict(code=code)))
print('NB_JOB_EXIT', code, flush=True)
'''


def run_cli(*args, timeout=180, **kw):
    return subprocess.run([str(batch.CLI_PYTHON), "-X", "utf8", str(HERE / "cli_adapter.py"), *args],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **kw)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    info = v2_jobs.prepare_bundle()
    parts = json.loads((batch.HANDOFF / "colab-upload-parts.json").read_text(encoding="utf-8"))
    parts += [{k: p[k] for k in ("name", "path", "md5")} for p in info["parts"]]
    script = LOCAL / "remote.py"
    script.write_text(REMOTE % dict(parts=repr([{k: p[k] for k in ("name", "md5")} for p in parts])), encoding="utf-8")
    compile(script.read_text(encoding="utf-8"), "remote", "exec")
    status = run_cli("status", "-s", NAME, timeout=60)
    assert status.returncode != 0, "session already exists; refusing to adopt it"
    state = LOCAL / "state.txt"
    exec_process = None
    try:
        while True:
            r = run_cli("new", "-s", NAME, "--gpu", "T4", timeout=180)
            if r.returncode == 0:
                break
            state.write_text("queued: " + (r.stdout + r.stderr)[-300:])
            time.sleep(180)
        state.write_text("uploading")
        for part in parts:
            for attempt in range(6):
                r = run_cli("upload", "-s", NAME, part["path"], "/content/" + part["name"], timeout=900)
                if r.returncode == 0:
                    break
                time.sleep(min(120, 10 * 2 ** attempt))
            else:
                raise RuntimeError("upload failed " + part["name"])
        r = run_cli("upload", "-s", NAME, str(NOTEBOOK), "/content/in.ipynb", timeout=300)
        assert r.returncode == 0, r.stdout[-300:]
        state.write_text("running " + time.strftime("%H:%M:%S"))
        log = (LOCAL / "train.log").open("w", encoding="utf-8")
        exec_process = subprocess.Popen([str(batch.CLI_PYTHON), "-X", "utf8", str(HERE / "cli_adapter.py"), "exec", "-s", NAME,
                                         "--timeout", "0", "-f", str(script)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        last_partial = time.monotonic()
        while exec_process.poll() is None:
            time.sleep(60)
            if time.monotonic() - last_partial > 1800:
                last_partial = time.monotonic()
                r = run_cli("download", "-s", NAME, "/content/nb-partial.zip", str(LOCAL / "partial.zip"), timeout=600)
        state.write_text("downloading")
        for remote, local in (("/content/nb-final.zip", "final.zip"), ("/content/nb-models.zip", "models.zip"), ("/content/nb-exit.json", "exit.json")):
            r = run_cli("download", "-s", NAME, remote, str(LOCAL / local), timeout=900)
            assert r.returncode == 0, (remote, r.stdout[-300:])
        code = json.loads((LOCAL / "exit.json").read_text())["code"]
        for archive in ("final.zip", "models.zip"):
            with zipfile.ZipFile(LOCAL / archive) as z:
                assert z.testzip() is None
                z.extractall(FINAL_DIR if archive == "final.zip" else LOCAL / "models")
        state.write_text(f"done, papermill exit code {code}")
    except BaseException as error:
        state.write_text("failed: " + repr(error)[-400:])
        raise
    finally:
        if exec_process is not None and exec_process.poll() is None:
            exec_process.kill()
        run_cli("stop", "-s", NAME, timeout=90)


if __name__ == "__main__":
    main()
