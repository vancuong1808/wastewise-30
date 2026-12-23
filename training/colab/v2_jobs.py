"""Package dataset v2 (v2r3 / v2r3w) extra Colab upload parts and supervise the two ResNet-50 15-label jobs."""
import argparse
from collections import Counter
import csv
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import psutil
import batch

ROOT = batch.ROOT
ARTIFACTS = Path("E:/cnntention-data/w30-v2")
READY_ROOT = Path("E:/cnntention-data/dataset-v2/ready")
MANIFEST_DIR = Path("E:/cnntention-data/dataset-v2-r3")
V2R3_MANIFEST = MANIFEST_DIR / "dataset_v2r3_manifest.csv"
V2R3W_MANIFEST = MANIFEST_DIR / "dataset_v2r3w_manifest.csv"
STATE = ROOT / "handoff/colab-v2-state.json"
REPORT = ROOT / "handoff/colab-v2-report.md"


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def old_part_members() -> set[str]:
    parts = json.loads((ROOT / "handoff/colab-upload-parts.json").read_text(encoding="utf-8"))
    members = set()
    for p in parts:
        with zipfile.ZipFile(p["path"]) as zf:
            members.update(zf.namelist())
    return members


def resolve_extra_file(row: dict, cp: str) -> Path:
    cand = READY_ROOT / cp
    if cand.is_file():
        return cand
    for col in ("asset_path", "local_path", "path"):
        val = (row.get(col) or "").strip()
        if val and Path(val).is_file():
            return Path(val)
    raise FileNotFoundError(f"Missing extra image for v2 bundle: id={row.get('id')} cp={cp}")


def sanitize_manifest_bytes(rows_list: list[dict]) -> bytes:
    """Keep only clean canonical columns with zero local Windows drive paths."""
    fields = ["id", "path", "canonical_path", "source", "fine_label", "label15",
              "parent_id", "split", "split_policy", "sha256", "origin"]
    out = []
    for r in rows_list:
        cp = (r.get("canonical_path") or r.get("path") or "").replace("\\", "/")
        rec = {k: (r.get(k) or "") for k in fields}
        rec["path"] = cp
        rec["canonical_path"] = cp
        assert all(":\\" not in v and ":/Users/" not in v for v in rec.values()), rec
        out.append(rec)
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(out)
    return buf.getvalue().encode("utf-8")


def prepare_bundle(max_part_bytes: int = 90 * 1024 * 1024) -> dict:
    """Build shared extra part(s) containing both sanitized manifests + all 2,264 non-legacy images."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    meta_path = ARTIFACTS / "extra-parts.json"
    sha_r3 = digest(V2R3_MANIFEST)
    sha_r3w = digest(V2R3W_MANIFEST)
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if (old.get("v2r3_manifest_sha256") == sha_r3
                and old.get("v2r3w_manifest_sha256") == sha_r3w
                and all(Path(p["path"]).is_file() and digest(Path(p["path"]), "md5") == p["md5"]
                        for p in old.get("parts", []))):
            return old

    old_members = old_part_members()
    r3_rows = load_rows(V2R3_MANIFEST)
    r3w_rows = load_rows(V2R3W_MANIFEST)
    assert len(r3_rows) == 9096, len(r3_rows)
    assert len(r3w_rows) == 10335, len(r3w_rows)

    # Verify v2r3 non-legacy paths are a subset of v2r3w non-legacy paths
    extra_map = {}  # archive_rel_path -> local Path
    for label, rows_list in (("v2r3w", r3w_rows), ("v2r3", r3_rows)):
        for r in rows_list:
            cp = (r.get("canonical_path") or r.get("path") or "").replace("\\", "/")
            rel = cp.removeprefix("package/")
            if rel in old_members:
                continue
            if rel not in extra_map:
                extra_map[rel] = resolve_extra_file(r, cp)

    r3_bytes = sanitize_manifest_bytes(r3_rows)
    r3w_bytes = sanitize_manifest_bytes(r3w_rows)

    # Clean stale part zips before writing
    for stale in ARTIFACTS.glob("v2r3w-extra-part*.zip"):
        stale.unlink()

    parts = []
    zf = None
    cur_size = 0
    idx = 0

    def open_next():
        nonlocal zf, cur_size, idx
        if zf is not None:
            zf.close()
        idx += 1
        p = ARTIFACTS / f"v2r3w-extra-part{idx:02d}.zip"
        zf = zipfile.ZipFile(p.with_suffix(".zip.pending"), "w", compression=zipfile.ZIP_STORED)
        parts.append(dict(path=str(p), name=p.name, pending=str(p.with_suffix(".zip.pending")), entries=0))
        cur_size = 0

    open_next()
    zf.writestr("dataset_v2r3_manifest.csv", r3_bytes)
    zf.writestr("dataset_v2r3w_manifest.csv", r3w_bytes)
    parts[-1]["entries"] += 2
    cur_size += len(r3_bytes) + len(r3w_bytes)

    for rel in sorted(extra_map):
        src_file = extra_map[rel]
        fsz = src_file.stat().st_size
        if cur_size > 0 and cur_size + fsz > max_part_bytes:
            open_next()
        zf.write(src_file, rel)
        parts[-1]["entries"] += 1
        cur_size += fsz

    if zf is not None:
        zf.close()

    clean_parts = []
    for p in parts:
        Path(p["pending"]).replace(p["path"])
        fp = Path(p["path"])
        clean_parts.append(dict(
            name=p["name"],
            path=str(fp),
            bytes=fp.stat().st_size,
            md5=digest(fp, "md5"),
            entries=p["entries"],
        ))

    info = dict(
        v2r3_manifest_sha256=sha_r3,
        v2r3w_manifest_sha256=sha_r3w,
        extra_images=len(extra_map),
        total_extra_bytes=sum(p["bytes"] for p in clean_parts),
        parts=clean_parts,
    )
    meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Prepared v2 extra bundle: {len(extra_map)} extra images in {len(clean_parts)} parts ({info['total_extra_bytes']/1e6:.1f} MB)", flush=True)
    return info


GROUPS = {
    "default": ["w30-batch-v2r3-r50-s42", "w30-batch-v2r3w-r50-s42"],
    "a1": ["w30-batch-v2r3w-a1d-s42"],
    "c2": ["w30-batch-v2r3w-r50-c2-s42"],
    "base3": ["w30-batch-v2r3w-r50-s123", "w30-batch-v2r3w-r50-s777"],
    "c2x3": ["w30-batch-v2r3w-r50-c2-s123", "w30-batch-v2r3w-r50-c2-s777"],
    "arch3": ["w30-batch-v2r3w-sed-reg-s42", "w30-batch-v2r3w-se-rxd-s42", "w30-batch-v2r3w-se-r101d-s42"],
    "rxd3": ["w30-batch-v2r3w-se-rxd-s123", "w30-batch-v2r3w-se-rxd-s777"],
    "ser50": ["w30-batch-v2r3w-se-r50-s42"],
    "a1c2": ["w30-batch-v2r3w-a1d-s42", "w30-batch-v2r3w-r50-c2-s42"],
}
ALL_JOB_NAMES = [
    "w30-batch-v2r3-r50-s42",
    "w30-batch-v2r3w-r50-s42",
    "w30-batch-v2r3w-a1d-s42",
    "w30-batch-v2r3w-r50-c2-s42",
    "w30-batch-v2r3w-r50-s123",
    "w30-batch-v2r3w-r50-s777",
    "w30-batch-v2r3w-r50-c2-s123",
    "w30-batch-v2r3w-r50-c2-s777",
    "w30-batch-v2r3w-se-r50-s42",
    "w30-batch-v2r3w-sed-reg-s42",
    "w30-batch-v2r3w-se-rxd-s42",
    "w30-batch-v2r3w-se-r101d-s42",
    "w30-batch-v2r3w-se-rxd-s123",
    "w30-batch-v2r3w-se-rxd-s777",
]
GROUPS["all"] = list(ALL_JOB_NAMES)


def make_jobs(bundle: dict | None = None, group: str = "all") -> dict:
    info = bundle or prepare_bundle()
    extra_parts = [{k: p[k] for k in ("name", "path", "md5")} for p in info["parts"]]
    r3_rows = load_rows(V2R3_MANIFEST)
    r3w_rows = load_rows(V2R3W_MANIFEST)
    r3_pc = dict(sorted(Counter(r["label15"] for r in r3_rows).items()))
    r3w_pc = dict(sorted(Counter(r["label15"] for r in r3w_rows).items()))

    def base_v2r3w(name: str, seed: int, **overrides) -> dict:
        cfg = dict(
            model="resnet50", arch="", wd=0.1, hours=4, phase="v2", seed=seed, labels=15,
            schedule="cosine", mix=0, sam=0,
            notebook="training/waste30-clean-resnet.ipynb",
            v2_manifest="/content/waste30-clean/dataset_v2r3w_manifest.csv",
            artifact_dir=str(ARTIFACTS / name),
            train_images=len(r3w_rows),
            per_class=r3w_pc,
            extra_parts=extra_parts,
            patient_infrastructure=True, upload_attempts=6, upload_workers=2,
        )
        cfg.update(overrides)
        return cfg

    registry = {
        "w30-batch-v2r3-r50-s42": dict(
            model="resnet50", arch="", wd=0.1, hours=4, phase="v2", seed=42, labels=15,
            schedule="cosine", mix=0, sam=0,
            notebook="training/waste30-clean-resnet.ipynb",
            v2_manifest="/content/waste30-clean/dataset_v2r3_manifest.csv",
            artifact_dir=str(ARTIFACTS / "w30-batch-v2r3-r50-s42"),
            train_images=len(r3_rows),
            per_class=r3_pc,
            extra_parts=extra_parts,
            patient_infrastructure=True, upload_attempts=6, upload_workers=2,
        ),
        "w30-batch-v2r3w-r50-s42": base_v2r3w("w30-batch-v2r3w-r50-s42", 42),
        "w30-batch-v2r3w-a1d-s42": base_v2r3w("w30-batch-v2r3w-a1d-s42", 42, arch="d"),
        "w30-batch-v2r3w-r50-c2-s42": base_v2r3w(
            "w30-batch-v2r3w-r50-c2-s42", 42, schedule="two_phase", mix=1, sam=1, hours=5),
        "w30-batch-v2r3w-r50-s123": base_v2r3w("w30-batch-v2r3w-r50-s123", 123),
        "w30-batch-v2r3w-r50-s777": base_v2r3w("w30-batch-v2r3w-r50-s777", 777),
        "w30-batch-v2r3w-se-r50-s42": base_v2r3w("w30-batch-v2r3w-se-r50-s42", 42, arch="se"),
        "w30-batch-v2r3w-sed-reg-s42": base_v2r3w(
            "w30-batch-v2r3w-sed-reg-s42", 42, arch="d,se,droppath,dropout", hours=5),
        "w30-batch-v2r3w-se-rxd-s42": base_v2r3w(
            "w30-batch-v2r3w-se-rxd-s42", 42, model="resnext50_32x4d_arch", arch="d,se", hours=7),
        "w30-batch-v2r3w-se-rxd-s123": base_v2r3w(
            "w30-batch-v2r3w-se-rxd-s123", 123, model="resnext50_32x4d_arch", arch="d,se", hours=7),
        "w30-batch-v2r3w-se-rxd-s777": base_v2r3w(
            "w30-batch-v2r3w-se-rxd-s777", 777, model="resnext50_32x4d_arch", arch="d,se", hours=7),
        "w30-batch-v2r3w-se-r101d-s42": base_v2r3w(
            "w30-batch-v2r3w-se-r101d-s42", 42, model="resnet101", arch="d,se", hours=7),
        "w30-batch-v2r3w-r50-c2-s123": base_v2r3w(
            "w30-batch-v2r3w-r50-c2-s123", 123, schedule="two_phase", mix=1, sam=1, hours=5),
        "w30-batch-v2r3w-r50-c2-s777": base_v2r3w(
            "w30-batch-v2r3w-r50-c2-s777", 777, schedule="two_phase", mix=1, sam=1, hours=5),
    }
    names = GROUPS[group]
    return {n: registry[n] for n in names}


def state_path(name: str) -> Path:
    return ROOT / "handoff" / (name.replace("w30-", "colab-") + ".json")


def read_states(jobs_dict: dict) -> dict:
    return {n: json.loads(state_path(n).read_text(encoding="utf-8"))
            for n in jobs_dict if state_path(n).exists()}


def complete(name: str, jobs_dict: dict, current: dict) -> bool:
    return str(jobs_dict[name]["seed"]) in current.get(name, {}).get("completed_seeds", {})


def live_worker(name: str, s: dict) -> bool:
    try:
        p = psutil.Process(s.get("pid") or -1)
        cmd = p.cmdline()
        return (p.is_running() and "--job" in cmd and cmd[cmd.index("--job") + 1] == name
                and any(Path(x).resolve() == Path(__file__).resolve() for x in cmd if x.endswith("v2_jobs.py")))
    except (psutil.Error, ValueError, IndexError, OSError):
        return False


def dry_run(group: str = "all") -> dict:
    """Verify bundle, member completeness, MD5s, and generated Colab scripts without calling Colab."""
    info = prepare_bundle()
    jobs_dict = make_jobs(info, group=group)
    base_parts = json.loads((ROOT / "handoff/colab-upload-parts.json").read_text(encoding="utf-8"))

    all_members = set()
    base_bytes = 0
    for p in base_parts:
        fp = Path(p["path"])
        assert fp.is_file() and digest(fp, "md5") == p["md5"], p["name"]
        base_bytes += fp.stat().st_size
        with zipfile.ZipFile(fp) as zf:
            all_members.update(zf.namelist())

    extra_bytes = 0
    for p in info["parts"]:
        fp = Path(p["path"])
        assert fp.is_file() and digest(fp, "md5") == p["md5"], p["name"]
        extra_bytes += fp.stat().st_size
        with zipfile.ZipFile(fp) as zf:
            all_members.update(zf.namelist())

    assert "dataset_v2r3_manifest.csv" in all_members
    assert "dataset_v2r3w_manifest.csv" in all_members

    # Verify every single train row in both manifests exists in the combined upload parts
    for tag, mpath in (("v2r3", V2R3_MANIFEST), ("v2r3w", V2R3W_MANIFEST)):
        rows_list = load_rows(mpath)
        missing = [r["canonical_path"] for r in rows_list
                   if (r.get("canonical_path") or r.get("path") or "").replace("\\", "/").removeprefix("package/") not in all_members]
        assert not missing, f"{tag} missing {len(missing)} files in upload parts: {missing[:3]}"

    # Compile generated Colab scripts for both jobs
    batch.JOBS = jobs_dict
    generated_scripts = {}
    for name, job in jobs_dict.items():
        assert name.startswith("w30-batch-")
        parts = base_parts + job["extra_parts"]
        script_path = batch.build_script(name, [job["seed"]], 0, parts)
        generated_scripts[name] = str(script_path)

    summary = dict(
        base_parts=len(base_parts),
        base_mb=round(base_bytes / 1e6, 2),
        extra_parts=len(info["parts"]),
        extra_mb=round(extra_bytes / 1e6, 2),
        total_upload_mb=round((base_bytes + extra_bytes) / 1e6, 2),
        extra_images=info["extra_images"],
        jobs={n: dict(train_images=j["train_images"], seed=j["seed"], model=j["model"],
                      arch=j.get("arch", ""), schedule=j["schedule"], mix=j["mix"], sam=j["sam"],
                      labels=j["labels"], v2_manifest=j["v2_manifest"], script=generated_scripts[n])
              for n, j in jobs_dict.items()},
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def supervise(group: str = "default"):
    info = prepare_bundle()
    jobs_dict = make_jobs(info, group=group)
    batch.JOBS = jobs_dict
    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel.CreateMutexW(None, False, "Local\\Waste30V2Supervisor")
    if not handle:
        raise ctypes.WinError()
    if kernel.GetLastError() == 183:
        return
    assert kernel.SetThreadExecutionState(0x80000001)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(ARTIFACTS).free > 3_000_000_000
    before = batch.usage()
    processes = {}
    started = set()
    while True:
        current = read_states(jobs_dict)
        active = {n for n in started if live_worker(n, current.get(n, {}))
                  or (n in processes and processes[n].poll() is None)}
        for name in [n for n in jobs_dict if n not in started and not complete(n, jobs_dict, current)][:max(0, 2 - len(active))]:
            log = (ROOT / "handoff" / (name + "-controller.log")).open("a", encoding="utf-8")
            processes[name] = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve()), "--job", name],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            log.close()
            started.add(name)
            active.add(name)
        current = read_states(jobs_dict)
        done = all(complete(n, jobs_dict, current) or n in started for n in jobs_dict) and not active and not any(s.get("owned") for s in current.values())
        status = "completed" if done and all(complete(n, jobs_dict, current) for n in jobs_dict) else ("finished_with_errors" if done else "running")
        batch.save_json(STATE, dict(
            status=status, phase="v2", group=group, pid=os.getpid(), updated=time.time(), max_parallel=2,
            active_sessions=sorted(active), sessions=current, usage_before=before,
            usage_after=batch.usage() if done else None,
        ))
        if done:
            kernel.SetThreadExecutionState(0x80000000)
            return
        time.sleep(15)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dataset v2 (15-label) Colab bundle + launcher.")
    ap.add_argument("--prepare", action="store_true", help="Only build extra upload parts.")
    ap.add_argument("--dry-run", action="store_true", help="Build parts, verify completeness, compile scripts (no Colab).")
    ap.add_argument("--group", choices=sorted(GROUPS.keys()), default="default",
                    help="Job group: default (v2r3+v2r3w s42), a1, c2, base3 (s123+s777), c2x3 (s123+s777), all.")
    ap.add_argument("--job", choices=ALL_JOB_NAMES)
    args = ap.parse_args()
    if args.prepare:
        prepare_bundle()
    elif args.dry_run:
        dry_run(group="all" if args.group == "default" else args.group)
    elif args.job:
        jobs_dict = make_jobs(group="all")
        batch.JOBS = jobs_dict
        batch.SEEDS = [jobs_dict[args.job]["seed"]]
        batch.worker(args.job)
    else:
        supervise(group=args.group)
