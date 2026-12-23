"""Local-only controller checks: python training/colab/test_batch.py."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from unittest.mock import patch
import zipfile

import batch


def main():
    assert batch.JOBS['w30-batch-r18-wd01']['hours'] >= 2
    assert batch.JOBS['w30-batch-r34-wd01']['hours'] >= 6
    allowed = {"MODELS", "TRAIN_SEEDS", "EPOCHS", "PATIENCE", "SCHEDULE", "SAM", "MIX", "ARCH",
               "LEARNING_RATE", "WEIGHT_DECAY", "DROP_PATH_MAX", "MODEL_DROP_PATH", "FC_DROPOUT",
               "LABEL_SMOOTHING", "BATCH_SIZE", "WARMUP_EPOCHS", "EMA_DECAY"}
    template = json.loads((batch.ROOT / "training/waste30-clean-resnet.ipynb").read_text(encoding="utf-8"))
    for name, job in batch.JOBS.items():
        cells = batch.model_cells(name, batch.SEEDS)
        scope = dict(os=types.SimpleNamespace(environ={}), math=math)
        for node in ast.parse(cells[1]).body:
            call = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) in ("os.environ.update", "os.environ.pop"))
            assignment = isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in allowed and t.id not in scope for t in node.targets)
            if call or assignment:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "config", "exec"), scope)
        assert scope["WEIGHT_DECAY"] == scope["LABEL_SMOOTHING"] == .1
        assert scope["MODELS"] == (job["model"],) and scope["TRAIN_SEEDS"] == (42, 123, 777)
        assert scope["EPOCHS"] == 100 and scope["PATIENCE"] == 20
        assert not scope["ARCH"] and not scope["SAM"] and not scope["MIX"] and scope["SCHEDULE"] == "cosine"
        original = cells[12].replace("    publish(seed, 0)\n", "").replace(
            "        publish(seed, epoch, snapshot=(epoch == 1 or epoch % 5 == 0))\n", "")
        assert original == "".join(template["cells"][12]["source"])
    assert batch.pending_seeds({"42": {}}) == [123, 777]
    assert batch.pending_seeds({'42': {}, '123': {}}) == [777]
    fixture = batch.ROOT / "runs/colab-batch-selfcheck"
    fixture.mkdir(parents=True, exist_ok=True)
    finished_central = fixture / 'finished-controller.json'
    finished_central.write_text(json.dumps({'status': 'finished'}), encoding='utf-8')
    followup_states = {name: {'owned': False, 'completed_seeds': {str(s): {} for s in batch.SEEDS}}
                       for name in batch.JOBS}
    followup_states['w30-batch-r18-wd01']['completed_seeds'].pop('777')
    followup_records, resumes = [], []
    with patch.object(batch, 'HANDOFF', fixture), patch.object(batch, 'CENTRAL', finished_central), patch.object(
        batch, 'read_states', return_value=followup_states), patch.object(batch.time, 'sleep'), patch.object(
        batch, 'save_json', side_effect=lambda path, value: followup_records.append(value)), patch.object(
        batch, 'supervise', side_effect=lambda resume: resumes.append(resume)):
        batch.finish_after_current()
    assert resumes == [True] and followup_records[0]['pending']['w30-batch-r18-wd01'] == [777]
    assert followup_records[0]['budgets_hours']['w30-batch-r34-wd01'] >= 6
    # Simulate the upstream CLI's encoding-less open under Windows legacy mode.
    fake_package = fixture / 'colab_cli'
    fake_package.mkdir(exist_ok=True)
    (fake_package / '__init__.py').write_text('contents = type("Contents", (), {})()\n', encoding='utf-8')
    unicode_file = fixture / 'unicode-script.py'
    unicode_file.write_text('# Tiếng Việt: \u008d\n', encoding='utf-8')
    (fake_package / 'cli.py').write_text(
        'import os, sys\ndef main():\n'
        '    assert sys.flags.utf8_mode == 1\n'
        '    with open(os.environ["W30_ENCODING_FIXTURE"]) as stream:\n'
        '        assert "\\u008d" in stream.read()\n'
        '    print("UTF8_ADAPTER_PASS")\n', encoding='utf-8')
    env = dict(os.environ, PYTHONUTF8='0', PYTHONPATH=str(fixture.resolve()),
               W30_ENCODING_FIXTURE=str(unicode_file.resolve()))
    result = subprocess.run([sys.executable, '-X', 'utf8=0', str(batch.HERE / 'cli_adapter.py')],
                            env=env, capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert result.returncode == 0 and 'UTF8_ADAPTER_PASS' in result.stdout, result.stderr
    (fixture / "colab-upload-parts.json").write_text(json.dumps([dict(name="test.zip", path="unused", md5="unused")]))
    name = "w30-batch-selftest"
    (fixture / 'colab-batch-selftest.json').write_text(json.dumps({'completed_seeds': {}}))
    live, actions, denied, sleeps = False, [], False, []

    def fake_cli(*args, **kwargs):
        nonlocal live, denied
        action = args[0]
        actions.append((action, args[2]))
        if action == "status":
            return (0, "IDLE") if live else (1, "Session not found")
        if action == "new":
            if not denied:
                denied = True
                return 1, "Allocation refused (precondition failed)."
            live = True
            return 0, "READY"
        if action == "upload":
            return 1, "Injected upload failure"
        if action == "stop":
            live = False
            return 0, "Stopped"
        raise AssertionError(args)

    clock = types.SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleeps.append)
    with patch.object(batch, "HANDOFF", fixture), patch.object(batch, "JOBS", {
        name: dict(model="resnet18", wd=.1, hours=2.5, artifact_dir=str(fixture/'alternate-artifacts'))
    }), patch.object(batch, "cli", fake_cli), patch.object(batch, "time", clock):
        batch.worker(name)
    state = json.loads((fixture / "colab-batch-selftest.json").read_text())
    assert Path(state['local_dir']) == fixture/'alternate-artifacts'
    assert sum(a == "new" for a, _ in actions) == 3
    assert sum(a == "stop" for a, _ in actions) == 2 and 180 in sleeps
    assert all(n == name for _, n in actions) and state["stopped"] and not state["owned"]
    assert state["status"] == "failed" and len(state["errors"]) == 2

    # A restart must skip completed seeds and retain the previous attempt directory.
    local = batch.ROOT / 'runs' / ('colab-' + name)
    (local / 'attempt-0').mkdir(exist_ok=True)
    completed = {'42': {'source_dir': 'retained'}, '123': {'source_dir': 'retained'}}
    state['completed_seeds'] = completed
    (fixture / 'colab-batch-selftest.json').write_text(json.dumps(state))
    actions.clear()
    with patch.object(batch, 'HANDOFF', fixture), patch.object(batch, 'JOBS', {
        name: dict(model='resnet18', wd=.1, hours=2.5)
    }), patch.object(batch, 'cli', fake_cli), patch.object(batch, 'time', clock), patch.object(
        batch, 'validate_seed', lambda folder, model, seed: {'source_dir': str(folder)}):
        batch.worker(name)
    resumed = json.loads((fixture / 'colab-batch-selftest.json').read_text())
    assert resumed['remaining_seeds'] == [777] and resumed['attempt'] == 2
    assert set(resumed['completed_seeds']) == {'42', '123'}

    root = fixture / "publisher"
    root.mkdir(exist_ok=True)
    out = root / "out"
    out.mkdir(exist_ok=True)
    for seed in (42, 123):
        (out / f"resnet18-seed{seed}.pt").write_bytes(f"dummy-{seed}".encode())
    fn = next(n for n in ast.parse(batch.BOOTSTRAP).body if isinstance(n, ast.FunctionDef) and n.name == "publish")
    source = ast.unparse(fn).replace("/content/", root.resolve().as_posix() + "/")
    scope = dict(Path=Path, zipfile=zipfile, json=json, time=time, out=out,
                 MODELS=("resnet18",), completed=[], last_snapshot=None)
    exec(source, scope)
    scope["publish"](42, 93, seed_done=True)
    immutable = root / "w30-seed42.zip"
    digest = hashlib.sha256(immutable.read_bytes()).hexdigest()
    scope["publish"](123, 5, snapshot=True)
    with zipfile.ZipFile(root / "w30-current.zip") as z:
        assert "resnet18-seed123.pt" in z.namelist() and "resnet18-seed42.pt" not in z.namelist()
    scope["publish"](123, 99, seed_done=True)
    assert hashlib.sha256(immutable.read_bytes()).hexdigest() == digest
    scope["publish"](None, 0, done=True)
    with zipfile.ZipFile(root / "w30-final.zip") as z:
        assert not any(n.endswith(".pt") for n in z.namelist())
        assert json.loads(z.read("SNAPSHOT.json"))["done"]
    print("PASS configs/fit fidelity, pending seeds, one retry/owned-only cleanup, immutable per-seed and final snapshots; no Colab calls")


if __name__ == "__main__":
    main()
