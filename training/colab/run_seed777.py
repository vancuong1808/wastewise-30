PARTS = [{'name': 'waste30-clean.part01.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part01.zip', 'bytes': 90168616, 'md5': '0bab947e7c18532a9ac8bbaeb896355d', 'entries': 1422}, {'name': 'waste30-clean.part02.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part02.zip', 'bytes': 90192736, 'md5': '2f64fefa55f53700d83613bec02a4f04', 'entries': 1293}, {'name': 'waste30-clean.part03.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part03.zip', 'bytes': 90173450, 'md5': '7caa3f914f1f84219881feb77f145972', 'entries': 1238}, {'name': 'waste30-clean.part04.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part04.zip', 'bytes': 90230062, 'md5': '39c82183312f22c14ff9cc4f6cc52eb7', 'entries': 1584}, {'name': 'waste30-clean.part05.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part05.zip', 'bytes': 90185572, 'md5': '7352c054dfbb403b419fef4a7d050b2a', 'entries': 1353}, {'name': 'waste30-clean.part06.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part06.zip', 'bytes': 90184508, 'md5': '0b939fded8bd35124a530e17af7b9380', 'entries': 1435}, {'name': 'waste30-clean.part07.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part07.zip', 'bytes': 90121420, 'md5': 'dab2617b0e76922a389d56d0d24eec26', 'entries': 868}, {'name': 'waste30-clean.part08.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part08.zip', 'bytes': 90089287, 'md5': '70b61500ee7159e56ca7f7b85821aebc', 'entries': 846}, {'name': 'waste30-clean.part09.zip', 'path': 'C:\\Users\\ADMIN\\Documents\\code\\wastewise-30\\data\\colab-upload\\waste30-clean.part09.zip', 'bytes': 36488680, 'md5': '16bfb757e866a830bf1ce4565ca82f43', 'entries': 410}]
import csv, hashlib, json, os, platform, shutil, time, zipfile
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

# Notebook cell 1
import copy
import csv
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.stats import binomtest
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

# Generated experiment defaults; user environment may override them.
os.environ.setdefault('WASTE30_MODELS', 'resnet50')
os.environ.setdefault('WASTE30_ARCH', '')
os.environ.setdefault('WASTE30_SEEDS', '777')
os.environ.setdefault('WASTE30_SCHEDULE', 'cosine')
os.environ.setdefault('WASTE30_SAM', '0')
os.environ.setdefault('WASTE30_MIX', '0')

MANIFEST_PATH = os.environ.get("WASTE30_MANIFEST")    # manifest.csv của waste30-clean-external; None = tự tìm
ALISTAIRKING_PATH = os.environ.get("WASTE30_ALISTAIRKING")  # Thư mục 30 lớp gốc; None = tự tìm
STAGE = os.environ.get("WASTE30_STAGE", "benchmark")   # "ablation" | "benchmark"
ALL_EXTRAS = ("external", "stylized", "worn", "restored")
TRAIN_EXTRAS = ALL_EXTRAS     # chỉ dùng cho benchmark; () = chỉ alistairking sạch
ABLATIONS = {"core": (), "ext": ("external",), "ext+sty": ("external", "stylized"), "full": ALL_EXTRAS}
ABLATION_ARCH = "resnet18"
ABLATION_SEEDS = (42,)        # tăng lên (42, 123, 777) nếu còn quota GPU
CLASS_WEIGHTING = "sqrt_inv"  # "none" | "sqrt_inv": trọng số loss ∝ 1/sqrt(số ảnh train của lớp)
SPLIT_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)
NEAR_DUP_BITS = 3           # dHash 64 bit: khoảng cách Hamming ≤ 3 coi là ảnh gần trùng
# >>> Mỗi version chỉ sửa dòng này: "resnet18" | "resnet34" | "resnet50"
MODELS = tuple(os.environ.get("WASTE30_MODELS", "resnet18").split(","))
TRAIN_SEEDS = tuple(int(s) for s in os.environ.get("WASTE30_SEEDS", "42,123,777").split(","))
EPOCHS = 100
WARMUP_EPOCHS = 5
PATIENCE = 100   # dừng nếu val macro-F1 không lập best mới sau ngần này epoch
BATCH_SIZE = 128
LEARNING_RATE = float(os.environ.get("WASTE30_LR", "1e-3"))
WEIGHT_DECAY = float(os.environ.get("WASTE30_WD", "0.05"))
LABEL_SMOOTHING = 0.1
EMA_DECAY = 0.998
NATIVE_SIZE = 256
CROP_SIZE = 224
CROP_SCALE = (0.6, 1.0)     # Không cắt quá nhỏ: ảnh real_world dễ chỉ còn nền
RANDOM_ERASING = 0.15
# >>> "cosine" = baseline một chu kỳ EPOCHS; "two_phase" = PHASE1 cosine rồi PHASE2 one-cycle từ best EMA
SCHEDULE = os.environ.get("WASTE30_SCHEDULE", "cosine")
SAM = os.environ.get("WASTE30_SAM", "0") == "1"   # two_phase: cả pha 1; cosine: SAM_LAST_EPOCHS cuối
SAM_LAST_EPOCHS = 20
MIX = os.environ.get("WASTE30_MIX", "0") == "1"   # mỗi batch: Mixup hoặc CutMix (50/50)
MIXUP_ALPHA, CUTMIX_ALPHA = 0.2, 1.0
SAM_RHO = 0.05
PHASE1_EPOCHS, PHASE2_EPOCHS = 20, 60              # tổng bằng EPOCHS của baseline
ONE_CYCLE_UP = 0.3                                  # phần pha 2 dành cho đoạn tăng LR
LR_FIND_EPOCHS, LR_FIND_MIN, LR_FIND_MAX = 2, 1e-6, 1e-2
ARCH = frozenset(a.strip() for a in os.environ.get("WASTE30_ARCH", "").split(",") if a.strip())
assert ARCH <= {"d", "eca", "droppath", "dropout", "gem", "ms"}, ARCH
DROP_PATH_MAX = float(os.environ.get("WASTE30_DROP_PATH", "0.1"))
MODEL_DROP_PATH = float(os.environ["WASTE30_DROP_PATH"]) if "WASTE30_DROP_PATH" in os.environ else None
FC_DROPOUT = 0.2
assert math.isfinite(LEARNING_RATE) and LEARNING_RATE > 0
assert math.isfinite(WEIGHT_DECAY) and WEIGHT_DECAY >= 0
assert 0 <= DROP_PATH_MAX < 1 and (MODEL_DROP_PATH is None or 0 <= MODEL_DROP_PATH < 1)
SMOKE = os.environ.get("WASTE30_SMOKE") == "1"

NUM_CLASSES = 30
DOMAINS = ("default", "real_world")   # domain của alistairking; ảnh chỉ-train: external/stylized/worn/restored
assert STAGE in ("ablation", "benchmark"), STAGE
if STAGE == "ablation":
    TRAIN_EXTRAS, TRAIN_SEEDS = ALL_EXTRAS, ABLATION_SEEDS
    VARIANTS = {name: (ABLATION_ARCH, extras) for name, extras in ABLATIONS.items()}
else:
    VARIANTS = {name: (name, TRAIN_EXTRAS) for name in MODELS}
ARCHS = tuple(dict.fromkeys(arch for arch, _ in VARIANTS.values()))
MODELS = tuple(VARIANTS)      # nhãn dùng trong bảng và biểu đồ
kaggle = Path("/kaggle/input").is_dir()
out = (Path("/kaggle/working") if kaggle else Path("runs")) / (
    "waste30-clean-resnet-" + STAGE
    + ("" if STAGE == "ablation" else "-" + ("+".join(TRAIN_EXTRAS) or "core") + "-" + "+".join(MODELS)) + ("" if SCHEDULE == "cosine" else "-twophase") + ("-sam" if SAM else "") + ("-mix" if MIX else "") + ("-arch-" + "+".join(sorted(ARCH)) if ARCH else "") + "".join("-" + key.removeprefix("WASTE30_").lower() + "-" + format(float(os.environ[key]), ".8g") for key in ("WASTE30_LR", "WASTE30_WD", "WASTE30_DROP_PATH") if key in os.environ) + ("-smoke" if SMOKE else "")
)
out = Path("/content/waste30-runs/cosine100-seed777")
out.mkdir(parents=True, exist_ok=True)
(out / "environment.json").write_text(json.dumps(environment, indent=2))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cuda = device.type == "cuda"
n_gpus = torch.cuda.device_count()
torch.backends.cudnn.benchmark = True
print("Device:", device, "| GPUs:", n_gpus, "| CPUs:", os.cpu_count(), "| Output:", out.resolve())

# Notebook cell 3
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def is_alistairking(path):
    if not path.is_dir():
        return False
    class_dirs = [p for p in path.iterdir() if p.is_dir()]
    return len(class_dirs) == NUM_CLASSES and all(
        (p / domain).is_dir() for p in class_dirs for domain in DOMAINS
    )


def search(predicate, what):
    for base in (Path("data"), Path("../data"), Path("/kaggle/input")):
        if not base.is_dir():
            continue
        if predicate(base):
            return base
        candidates = sorted(p for p in base.rglob("*") if predicate(p))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise ValueError(f"Có nhiều {what}, hãy đặt đường dẫn: {candidates}")
    raise FileNotFoundError(f"Không tìm thấy {what}: gắn dataset bằng Add Input hoặc đặt đường dẫn.")


manifest_path = Path(MANIFEST_PATH) if MANIFEST_PATH else search(
    lambda p: p.name == "manifest.csv" and (p.parent / "worn").is_dir(), "manifest.csv")
with manifest_path.open(encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
# Bản đầy đủ: mọi ảnh nằm trong dataset (root=package). Bản lite: ảnh alistairking đọc từ dataset gốc.
needs_raw = any(r["root"] == "alistairking" for r in rows)
alistairking_root = (Path(ALISTAIRKING_PATH) if ALISTAIRKING_PATH else
                     search(is_alistairking, "thư mục alistairking")) if needs_raw else None
roots = {"alistairking": alistairking_root, "package": manifest_path.parent}
classes = sorted({r["label"] for r in rows})
assert len(classes) == NUM_CLASSES, len(classes)
class_index = {name: i for i, name in enumerate(classes)}
rows = [r for r in rows if r["split_policy"] != "train_only" or r["domain"] in TRAIN_EXTRAS]
if SMOKE:
    per_key = Counter()
    rows = [r for r in rows if (per_key.update([(r["label"], r["domain"])]) or
                                per_key[r["label"], r["domain"]] <= 6)]
records = [dict(path=roots[r["root"]] / r["path"], rel=f'{r["root"]}/{r["path"]}',
                label=class_index[r["label"]], domain=r["domain"], group=r["group_id"],
                train_only=r["split_policy"] == "train_only", source=r["source"]) for r in rows]
print("Manifest:", manifest_path, "| alistairking gốc:", alistairking_root or "không cần (bản đầy đủ)")
print(len(classes), "lớp |", len(records), "ảnh | chỉ-train:", dict(Counter(r["domain"] for r in records if r["train_only"])))


def load(record):
    with Image.open(record["path"]) as image:
        size, mode = image.size, image.mode
        rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
    gray = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    dhash = np.packbits((gray[:, 1:] > gray[:, :-1]).ravel())
    if rgb.size != (NATIVE_SIZE, NATIVE_SIZE):
        scale = NATIVE_SIZE / min(rgb.size)
        w, h = max(NATIVE_SIZE, round(rgb.width * scale)), max(NATIVE_SIZE, round(rgb.height * scale))
        rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
        left, top = (w - NATIVE_SIZE) // 2, (h - NATIVE_SIZE) // 2
        rgb = rgb.crop((left, top, left + NATIVE_SIZE, top + NATIVE_SIZE))
    return np.asarray(rgb, dtype=np.uint8), size, mode, digest, dhash


started = time.perf_counter()
images = np.empty((len(records), NATIVE_SIZE, NATIVE_SIZE, 3), dtype=np.uint8)
with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 2) * 2)) as pool:
    for i, (pixels, size, mode, digest, dhash) in enumerate(pool.map(load, records)):
        images[i] = pixels
        records[i].update(size=size, mode=mode, sha=digest, dhash=dhash)
labels = np.array([r["label"] for r in records])
domains = np.array([r["domain"] for r in records])
train_only = np.array([r["train_only"] for r in records])
print(f"Đọc xong {len(records)} ảnh trong {time.perf_counter() - started:.0f}s "
      f"| RAM ảnh: {images.nbytes / 2**30:.2f} GB")
print("Kích thước gốc:", dict(Counter(r["size"] for r in records).most_common(5)))
print("Chế độ màu:", dict(Counter(r["mode"] for r in records)))

counts = Counter((r["label"], r["domain"]) for r in records)
all_domains = DOMAINS + tuple(TRAIN_EXTRAS)
print(f"\n{'class':<28}" + "".join(f"{d:>11}" for d in all_domains) + f"{'tổng':>7}")
for label, name in enumerate(classes):
    c = [counts[label, d] for d in all_domains]
    print(f"{name:<28}" + "".join(f"{v:>11}" for v in c) + f"{sum(c):>7}")


# Notebook cell 5
core_idx = [i for i in range(len(records)) if not train_only[i]]
extra_idx = [i for i in range(len(records)) if train_only[i]]
excluded = Counter()

# 1) Trùng hoàn toàn trong phần lõi: cùng nhãn giữ 1 ảnh, khác nhãn loại cả nhóm.
by_sha = defaultdict(list)
for i in core_idx:
    by_sha[records[i]["sha"]].append(i)
kept = []
for indices in by_sha.values():
    if len({labels[i] for i in indices}) > 1:
        excluded["exact_dup_conflicting_labels"] += len(indices)
    else:
        kept.append(min(indices))
        excluded["exact_dup_same_label"] += len(indices) - 1
core_sha = {records[i]["sha"] for i in core_idx}
extras, seen_sha = [], set()
for i in extra_idx:          # ảnh chỉ-train trùng ảnh lõi hoặc trùng nhau thì bỏ
    sha = records[i]["sha"]
    if sha in core_sha or sha in seen_sha:
        excluded["extra_exact_dup"] += 1
    else:
        seen_sha.add(sha)
        extras.append(i)
kept.sort()
everything = kept + extras
position_of = {index: p for p, index in enumerate(everything)}

# 2) Cạnh "cùng cụm": cùng group_id trong manifest, hoặc dHash Hamming ≤ NEAR_DUP_BITS.
edges = []
first_in_group = {}
for index in everything:
    g = records[index]["group"]
    if g in first_in_group:
        edges.append((first_in_group[g], index, -1))
    else:
        first_in_group[g] = index
bits = torch.from_numpy(np.unpackbits(np.stack([records[i]["dhash"] for i in everything]), axis=1)).float()
bits = bits.to(device)
ones = bits.sum(dim=1)
near_pairs = []
for start in range(0, len(everything), 2048):
    block = bits[start:start + 2048]
    distance = ones[start:start + 2048, None] + ones[None, :] - 2 * block @ bits.T
    rows_, cols = torch.nonzero(distance <= NEAR_DUP_BITS, as_tuple=True)
    for a, b, d in zip((rows_ + start).tolist(), cols.tolist(), distance[rows_, cols].tolist()):
        if a < b:
            near_pairs.append((everything[a], everything[b], int(d)))
del bits
edges += near_pairs

# 3) Cụm lõi chỉ dùng cạnh lõi–lõi, nên split lõi không phụ thuộc TRAIN_EXTRAS.
parent = {i: i for i in kept}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for a, b, _ in edges:
    if not train_only[a] and not train_only[b]:
        parent[find(a)] = find(b)
clusters = defaultdict(list)
for index in kept:
    clusters[find(index)].append(index)
clusters = list(clusters.values())
sizes = Counter(len(c) for c in clusters)
cross_label = sum(labels[a] != labels[b] for a, b, _ in near_pairs)
cross_source = sum(train_only[a] != train_only[b] for a, b, _ in near_pairs)
largest = max(len(c) for c in clusters)
print(f"Cặp gần trùng: {len(near_pairs)} (khác nhãn: {cross_label}, lõi↔chỉ-train: {cross_source})")
print("Kích thước cụm lõi:", dict(sorted(sizes.items())), "| cụm lớn nhất:", largest)
if largest > 0.01 * len(kept):
    print("CẢNH BÁO: cụm quá lớn, có thể do ngưỡng dHash lỏng. Hãy giảm NEAR_DUP_BITS và xem near-duplicates.png.")
write_rows = [dict(a=records[a]["rel"], b=records[b]["rel"], hamming=d,
                   same_label=bool(labels[a] == labels[b]), same_domain=bool(domains[a] == domains[b]))
              for a, b, d in near_pairs]
if write_rows:
    with (out / "near-duplicates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(write_rows[0]))
        writer.writeheader()
        writer.writerows(write_rows)

# 4) Chia lõi 70/15/15, phân tầng theo (label, domain) của ảnh đầu cụm.
splits = {"train": [], "val": [], "test": []}
strata = defaultdict(list)
for cluster in clusters:
    cluster = sorted(cluster)
    strata[labels[cluster[0]], domains[cluster[0]]].append(cluster)
rng = random.Random(SPLIT_SEED)
for key in sorted(strata):
    groups = sorted(strata[key])
    rng.shuffle(groups)
    total = sum(map(len, groups))
    targets = {"train": round(total * SPLIT_RATIOS[0]), "val": round(total * SPLIT_RATIOS[1])}
    filled = Counter()
    for group in groups:
        name = next((s for s in ("train", "val") if filled[s] < targets[s]), "test")
        splits[name].extend(group)
        filled[name] += len(group)

# 5) Ảnh chỉ-train vào train, trừ ảnh nối (trực tiếp hoặc qua ảnh chỉ-train khác) tới ảnh val/test.
held_out = set(splits["val"]) | set(splits["test"])
extra_parent = {i: i for i in extras}


def find_extra(x):
    while extra_parent[x] != x:
        extra_parent[x] = extra_parent[extra_parent[x]]
        x = extra_parent[x]
    return x


tainted = set()
for a, b, _ in edges:
    if train_only[a] and train_only[b]:
        extra_parent[find_extra(a)] = find_extra(b)
for a, b, _ in edges:
    for x, y in ((a, b), (b, a)):
        if train_only[x] and y in held_out:
            tainted.add(x)
tainted_roots = {find_extra(i) for i in tainted}
leak_dropped = Counter()
for i in extras:
    if find_extra(i) in tainted_roots:
        leak_dropped[domains[i]] += 1
    else:
        splits["train"].append(i)
for name in splits:
    splits[name].sort()
assert len(set().union(*splits.values())) == sum(map(len, splits.values()))
assert not train_only[splits["val"] + splits["test"]].any()

split_of = {i: name for name, indices in splits.items() for i in indices}
group_of = {i: g for g, cluster in enumerate(clusters) for i in cluster}
lines = []
with (out / "split.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["path", "class", "domain", "source", "split", "group"])
    for i in sorted(split_of, key=lambda i: records[i]["rel"]):
        writer.writerow([records[i]["rel"], classes[labels[i]], domains[i], records[i]["source"],
                         split_of[i], group_of.get(i, "")])
        if split_of[i] != "train":
            lines.append(f'{records[i]["rel"]},{split_of[i]}')
fingerprint = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]

print(f"\n{'split':<6} {'tổng':>6}" + "".join(f"{d:>11}" for d in all_domains))
for name, indices in splits.items():
    d = Counter(domains[indices])
    print(f"{name:<6} {len(indices):>6}" + "".join(f"{d[x]:>11}" for x in all_domains))
print("Ảnh loại:", dict(excluded), "| ảnh chỉ-train bỏ vì nối tới val/test:", dict(leak_dropped))
print("Split fingerprint (val/test):", fingerprint)
assert sum(map(len, splits.values())) + sum(excluded.values()) + sum(leak_dropped.values()) == len(records)

assert fingerprint == "66e614e382c1"
assert {k: len(v) for k,v in splits.items()} == {"train":8071,"val":1193,"test":1181}


# Notebook cell 6
# Ảnh mẫu: mỗi lớp 2 ảnh cho mỗi domain (10 lớp ngẫu nhiên)
show_rng = random.Random(SPLIT_SEED)
shown = sorted(show_rng.sample(range(len(classes)), min(10, len(classes))))
show_domains = DOMAINS + tuple(TRAIN_EXTRAS)
fig, axes = plt.subplots(len(shown), 2 * len(show_domains), figsize=(4 * len(show_domains), 2.1 * len(shown)),
                         squeeze=False)
for row, label in zip(axes, shown):
    for col, domain in enumerate(show_domains):
        pool = [i for i in splits["train"] if labels[i] == label and domains[i] == domain]
        for k, index in enumerate(show_rng.sample(pool, min(2, len(pool)))):
            ax = row[2 * col + k]
            ax.imshow(images[index])
            ax.set_title(f"{classes[label][:22]}\n{domain}", fontsize=7)
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
fig.savefig(out / "data-samples.png", dpi=120)
plt.show()
plt.close(fig)

if near_pairs:
    sample = sorted(near_pairs, key=lambda p: (labels[p[0]] == labels[p[1]], p[2]))[:8]
    fig, axes = plt.subplots(len(sample), 2, figsize=(5, 2.4 * len(sample)), squeeze=False)
    for (a, b, d), row in zip(sample, axes):
        for ax, index in zip(row, (a, b)):
            ax.imshow(images[index])
            ax.set_title(f"{classes[labels[index]][:20]} · {domains[index]} · d={d}", fontsize=7)
            ax.axis("off")
    fig.suptitle("Cặp gần trùng (ưu tiên cặp khác nhãn)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "near-duplicates.png", dpi=120)
    plt.show()
    plt.close(fig)

# Notebook cell 8
core_train = [i for i in splits["train"] if not train_only[i]]
train_array = images[core_train]
pixel_mean = np.zeros(3)
pixel_sq = np.zeros(3)
for chunk in np.array_split(np.arange(len(core_train)), max(1, len(core_train) // 512)):
    x = train_array[chunk].astype(np.float32) / 255
    pixel_mean += x.mean(axis=(0, 1, 2)) * len(chunk)
    pixel_sq += (x ** 2).mean(axis=(0, 1, 2)) * len(chunk)
del train_array
MEAN = (pixel_mean / len(core_train)).tolist()
STD = np.sqrt(pixel_sq / len(core_train) - np.square(MEAN)).tolist()
print("Mean:", np.round(MEAN, 4), "| Std:", np.round(STD, 4))

train_transform = T.Compose([
    T.RandomResizedCrop(CROP_SIZE, scale=CROP_SCALE, antialias=True),
    T.RandomHorizontalFlip(),
    T.TrivialAugmentWide(),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(MEAN, STD),
    T.RandomErasing(p=RANDOM_ERASING, value=0),
])
eval_transform = T.Compose([
    T.CenterCrop(CROP_SIZE),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(MEAN, STD),
])


class ArrayDataset(Dataset):
    def __init__(self, indices, transform):
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        image = torch.from_numpy(images[index]).permute(2, 0, 1).contiguous()
        return self.transform(image), int(labels[index])


def variant_train(label):
    extras = VARIANTS[label][1]
    return [i for i in splits["train"] if not train_only[i] or domains[i] in extras]


def class_weights(indices):
    counts_ = np.bincount(labels[indices], minlength=NUM_CLASSES)
    if CLASS_WEIGHTING != "sqrt_inv":
        return [1.0] * NUM_CLASSES
    weights = 1 / np.sqrt(np.maximum(counts_, 1))
    return (weights / weights.mean()).tolist()


for label in MODELS:
    n = np.bincount(labels[variant_train(label)], minlength=NUM_CLASSES)
    print(f"{label:<10} train {n.sum():>6} ảnh | mỗi lớp {n.min()}–{n.max()}")

eval_rng = random.Random(SPLIT_SEED)
train_eval_indices = sorted(eval_rng.sample(core_train, min(len(core_train), len(splits["val"]))))
workers = 4


def loaders(seed, train_indices):
    def make(indices, transform, train):
        return DataLoader(
            ArrayDataset(indices, transform), batch_size=BATCH_SIZE if train else 2 * BATCH_SIZE,
            shuffle=train, drop_last=train and len(indices) > BATCH_SIZE,
            generator=torch.Generator().manual_seed(seed), num_workers=workers,
            persistent_workers=workers > 0, pin_memory=cuda,
        )
    return {
        "train": make(train_indices, train_transform, True),
        "train_eval": make(train_eval_indices, eval_transform, False),
        "val": make(splits["val"], eval_transform, False),
        "test": make(splits["test"], eval_transform, False),
    }


# Xem trước augmentation: cột đầu là ảnh gốc, 5 cột sau là ảnh train sau augmentation
torch.manual_seed(SPLIT_SEED)
preview = [i for i in splits["train"] if domains[i] == "default"][:2] + \
          [i for i in splits["train"] if domains[i] == "real_world"][:1] + \
          [i for i in splits["train"] if train_only[i]][:1]
std_t, mean_t = torch.tensor(STD)[:, None, None], torch.tensor(MEAN)[:, None, None]
fig, axes = plt.subplots(len(preview), 6, figsize=(12, 2.2 * len(preview)), squeeze=False)
for row, index in zip(axes, preview):
    row[0].imshow(images[index])
    row[0].set_title(f"gốc · {domains[index]}", fontsize=7)
    for ax in row[1:]:
        x, _ = ArrayDataset([index], train_transform)[0]
        ax.imshow((x * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy())
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
fig.savefig(out / "augmentation-preview.png", dpi=120)
plt.show()
plt.close(fig)
assert np.allclose(MEAN, [0.45779685264663805, 0.45779685264663805, 0.45779685264663805], atol=1e-7, rtol=0)
assert np.allclose(STD, [0.49821571066503956, 0.49821571066503956, 0.49821571066503956], atol=1e-7, rtol=0)


# Notebook cell 10
import math
import torch
from torch import nn
from torch.nn import functional as F


def shortcut(in_channels, out_channels, stride, arch=()):
    if in_channels == out_channels and stride == 1:
        return nn.Identity()
    if "d" in arch and stride > 1:   # ResNet-D: làm mịn bằng AvgPool rồi mới conv 1x1 stride 1, không bỏ 3/4 vị trí
        return nn.Sequential(nn.AvgPool2d(2, 2, ceil_mode=True, count_include_pad=False),
                             nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                         nn.BatchNorm2d(out_channels))


class ECA(nn.Module):
    # Efficient Channel Attention (Wang et al., 2020): conv1d trên vector kênh sau GAP, kernel k theo số kênh
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        self.k = t if t % 2 else t + 1
        self.weight = nn.Parameter(torch.empty(self.k).uniform_(-1 / math.sqrt(self.k), 1 / math.sqrt(self.k)))  # 1-D: không weight decay

    def forward(self, x):
        y = x.mean((2, 3)).unsqueeze(1)
        y = F.conv1d(y, self.weight.view(1, 1, -1), padding=self.k // 2).squeeze(1)
        return x * torch.sigmoid(y)[:, :, None, None]


def drop_path(x, p, training):
    # Stochastic depth theo mẫu: bỏ cả nhánh residual của một ảnh với xác suất p, chia (1-p) khi giữ
    if p == 0.0 or not training:
        return x
    keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - p)
    return x * keep / (1 - p)


class GeM(nn.Module):
    # One shared exponent; fp32 keeps powers/reductions finite under AMP.
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(3.0))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            p = self.p.clamp(min=1e-6)
            return x.float().clamp(min=1e-6).pow(p).mean((2, 3), keepdim=True).pow(1 / p)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, arch=()):
        super().__init__()
        self.out_channels = channels
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = shortcut(in_channels, channels, stride, arch)
        self.last_bn = self.bn2

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        return self.relu(self.shortcut(x) + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, arch=()):
        super().__init__()
        self.out_channels = channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, self.out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = shortcut(in_channels, self.out_channels, stride, arch)
        self.last_bn = self.bn3
        self.eca = ECA(self.out_channels) if "eca" in arch else nn.Identity()
        self.drop_path_p = 0.0

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.relu(self.bn2(self.conv2(residual)))
        residual = drop_path(self.eca(self.bn3(self.conv3(residual))), self.drop_path_p, self.training)
        return self.relu(self.shortcut(x) + residual)


class ResNet(nn.Module):
    def __init__(self, block, blocks_per_stage, num_classes, arch=(), drop_path_max=0.1, fc_dropout=0.2):
        super().__init__()
        if "d" in arch:   # ResNet-C: ba conv 3x3 thay conv 7x7
            self.stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
        stages, in_channels = [], 64
        for channels, count in zip((64, 128, 256, 512), blocks_per_stage):
            stride = 1 if channels == 64 else 2
            blocks = [block(in_channels, channels, stride, arch)]
            in_channels = channels * block.expansion
            blocks += [block(in_channels, channels, arch=arch) for _ in range(count - 1)]
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        if "droppath" in arch:   # tuyến tính từ 0 (block đầu) tới DROP_PATH_MAX (block cuối)
            all_blocks = [b for stage in stages for b in stage]
            for i, b in enumerate(all_blocks):
                b.drop_path_p = drop_path_max * i / max(1, len(all_blocks) - 1) if isinstance(b, Bottleneck) else 0.0
        self.pool = GeM() if "gem" in arch else nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(fc_dropout) if "dropout" in arch else nn.Identity()
        self.multi_scale = "ms" in arch
        if self.multi_scale:
            self.stage3_head = nn.Sequential(
                nn.Conv2d(256 * block.expansion, 256, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                GeM() if "gem" in arch else nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(in_channels + (256 if self.multi_scale else 0), num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (BasicBlock, Bottleneck)):
                nn.init.zeros_(module.last_bn.weight)

    def forward(self, x):
        x = self.stem(x)
        x3 = self.layer3(self.layer2(self.layer1(x)))
        features = self.pool(self.layer4(x3)).flatten(1)
        if self.multi_scale:
            features = torch.cat((features, self.stage3_head(x3).flatten(1)), dim=1)
        return self.fc(self.dropout(features))



import math
import torch
from torch import nn
from torch.nn import functional as F


def _reg_unit(a, b, k, stride=1, groups=1, relu=True):
    layers = [nn.Conv2d(a, b, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(b)]
    return nn.Sequential(*(layers + ([nn.ReLU(inplace=True)] if relu else [])))


class RegNetYBlock(nn.Module):
    # X block + SE (Y): 1x1 -> 3x3 group (stride) -> SE -> 1x1; SE rộng cs = round(cin / 4), gate nhân lên kênh bottleneck
    def __init__(self, cin, cout, stride, group_width=64):
        super().__init__()
        cb, cs = cout, round(cin * 0.25)
        self.pre = nn.Sequential(_reg_unit(cin, cb, 1), _reg_unit(cb, cb, 3, stride, cb // group_width))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cb, cs, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(cs, cb, 1), nn.Sigmoid())
        self.post = _reg_unit(cb, cout, 1, relu=False)
        self.skip = _reg_unit(cin, cout, 1, stride, relu=False) if stride != 1 or cin != cout else nn.Identity()

    def forward(self, x):
        z = self.pre(x)
        return torch.relu(self.post(z * self.gate(z)) + self.skip(x))


class RegNetY4GF(nn.Module):
    def __init__(self, num_classes, widths=(128, 192, 512, 1088), depths=(2, 6, 12, 2)):
        super().__init__()
        layers, cin = [_reg_unit(3, 32, 3, 2)], 32
        for cout, count in zip(widths, depths):
            for i in range(count):
                layers.append(RegNetYBlock(cin, cout, 2 if i == 0 else 1))
                cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():   # init pycls: conv N(0, sqrt(2 / (k*k*cout))), fc N(0, 0.01)
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / (m.kernel_size[0] * m.kernel_size[1] * m.out_channels)))
        nn.init.normal_(self.fc.weight, 0.0, 0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))



"""InceptionNeXt-T, independent PyTorch implementation of sail-sg/inceptionnext.

Source: https://github.com/sail-sg/inceptionnext/blob/main/models/inceptionnext.py
"""
import torch
from torch import nn


class InceptionDWConv2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        branch = channels // 8
        self.splits = (channels - 3 * branch, branch, branch, branch)
        self.square = nn.Conv2d(branch, branch, 3, padding=1, groups=branch)
        self.horizontal = nn.Conv2d(branch, branch, (1, 11), padding=(0, 5), groups=branch)
        self.vertical = nn.Conv2d(branch, branch, (11, 1), padding=(5, 0), groups=branch)

    def forward(self, x):
        identity, square, horizontal, vertical = x.split(self.splits, dim=1)
        return torch.cat((identity, self.square(square), self.horizontal(horizontal), self.vertical(vertical)), dim=1)


class InceptionNeXtBlock(nn.Module):
    def __init__(self, channels, mlp_ratio, drop_rate):
        super().__init__()
        self.mixer = InceptionDWConv2d(channels)
        self.norm = nn.BatchNorm2d(channels)
        hidden = channels * mlp_ratio
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))
        self.drop_rate = drop_rate

    def forward(self, x):
        residual = self.mlp(self.norm(self.mixer(x))) * self.gamma[None, :, None, None]
        return x + drop_path(residual, self.drop_rate, self.training)


class InceptionNeXtTiny(nn.Module):
    def __init__(self, num_classes=30, drop_path_rate=0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), nn.BatchNorm2d(96))
        stages, previous, index = [], 96, 0
        rates = torch.linspace(0, drop_path_rate, 18).tolist()
        for width, depth, ratio in zip((96, 192, 384, 768), (3, 3, 9, 3), (4, 4, 4, 3)):
            layers = [] if width == previous else [nn.BatchNorm2d(previous), nn.Conv2d(previous, width, 2, stride=2)]
            for _ in range(depth):
                layers.append(InceptionNeXtBlock(width, ratio, rates[index]))
                index += 1
            stages.append(nn.Sequential(*layers))
            previous = width
        self.stages = nn.Sequential(*stages)
        # Official head is an MLP (ratio 3), not a single classifier.
        self.head = nn.Sequential(nn.Linear(768, 2304), nn.GELU(), nn.LayerNorm(2304, eps=1e-6),
                                  nn.Linear(2304, num_classes))
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.head(self.stages(self.stem(x)).mean((2, 3)))

"""CvT-13 from microsoft/CvT's cls_cvt.py and cvt-13-224x224.yaml.

No positional embedding; attention scale follows the repo's full dim, not head dim.
"""
import torch
from torch import nn
from torch.nn import functional as F


class CvTLayerNorm(nn.LayerNorm):
    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.layer_norm(x.float(), self.normalized_shape, self.weight, self.bias, self.eps).to(x.dtype)


class CvTAttention(nn.Module):
    def __init__(self, dim, heads, has_cls):
        super().__init__()
        self.heads, self.has_cls, self.scale = heads, has_cls, dim ** -0.5
        self.conv = nn.ModuleList(nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=stride, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim)) for stride in (1, 2, 2))
        self.linear = nn.ModuleList(nn.Linear(dim, dim, bias=True) for _ in range(3))
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens, h, w):
        batch, _, dim = tokens.shape
        spatial = tokens[:, 1:] if self.has_cls else tokens
        image = spatial.transpose(1, 2).reshape(batch, dim, h, w)
        qkv = []
        for conv, linear in zip(self.conv, self.linear):
            x = conv(image).flatten(2).transpose(1, 2)
            if self.has_cls:
                x = torch.cat((tokens[:, :1], x), dim=1)
            qkv.append(linear(x).reshape(batch, -1, self.heads, dim // self.heads).transpose(1, 2))
        q, k, v = qkv
        # SDPA preserves repo scaling while avoiding a materialized 3136x784 attention map.
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scale)
        return self.proj(x.transpose(1, 2).reshape(batch, -1, dim))


class CvTBlock(nn.Module):
    def __init__(self, dim, heads, has_cls, drop_rate):
        super().__init__()
        self.norm1, self.norm2 = CvTLayerNorm(dim), CvTLayerNorm(dim)
        self.attn = CvTAttention(dim, heads, has_cls)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop_rate = drop_rate

    def forward(self, x, h, w):
        x = x + drop_path(self.attn(self.norm1(x), h, w), self.drop_rate, self.training)
        return x + drop_path(self.mlp(self.norm2(x)), self.drop_rate, self.training)


class CvTStage(nn.Module):
    def __init__(self, cin, dim, kernel, stride, padding, depth, heads, has_cls, drop_rate):
        super().__init__()
        self.embed = nn.Conv2d(cin, dim, kernel, stride=stride, padding=padding)
        self.norm = CvTLayerNorm(dim)
        # Store 1-D so the project's ndim-based groups do not decay the cls token.
        self.cls_token = nn.Parameter(torch.zeros(dim)) if has_cls else None
        rates = torch.linspace(0, drop_rate, depth).tolist()
        self.blocks = nn.ModuleList(CvTBlock(dim, heads, has_cls, rate) for rate in rates)
        if has_cls:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        x = self.embed(x)
        batch, dim, h, w = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))
        if self.cls_token is not None:
            x = torch.cat((self.cls_token.reshape(1, 1, dim).expand(batch, -1, -1), x), dim=1)
        for block in self.blocks:
            x = block(x, h, w)
        cls = x[:, 0] if self.cls_token is not None else None
        spatial = x[:, 1:] if self.cls_token is not None else x
        return spatial.transpose(1, 2).reshape(batch, dim, h, w), cls


class CvT13(nn.Module):
    def __init__(self, num_classes=30, drop_path_rate=0.1):
        super().__init__()
        self.stages = nn.ModuleList([
            CvTStage(3, 64, 7, 4, 2, 1, 1, False, 0),
            CvTStage(64, 192, 3, 2, 1, 2, 3, False, 0),
            CvTStage(192, 384, 3, 2, 1, 10, 6, True, drop_path_rate)])
        self.norm = CvTLayerNorm(384)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        self.head = nn.Linear(384, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)

    def forward(self, x):
        for stage in self.stages:
            x, cls = stage(x)
        return self.head(self.norm(cls))



def create_model(name, num_classes=30, arch=(), drop_path_max=0.1, model_drop_path=None, fc_dropout=0.2):
    arch = frozenset(arch)
    if not arch <= {"d", "eca", "droppath", "dropout", "gem", "ms"}:
        raise ValueError(f"Unknown architecture flags: {arch}")
    if not 0 <= drop_path_max < 1 or (model_drop_path is not None and not 0 <= model_drop_path < 1):
        raise ValueError("DropPath must be in [0, 1)")
    specs = {"resnet18": (BasicBlock, (2, 2, 2, 2)),
             "resnet34": (BasicBlock, (3, 4, 6, 3)),
             "resnet50": (Bottleneck, (3, 4, 6, 3))}
    if name in specs:
        return ResNet(*specs[name], num_classes, arch, drop_path_max, fc_dropout)
    if arch:
        raise ValueError("WASTE30_ARCH flags apply to ResNets only")
    if name == "regnety4gf":
        return RegNetY4GF(num_classes)
    if name == "inceptionnext_tiny":
        return InceptionNeXtTiny(num_classes, 0.0 if model_drop_path is None else model_drop_path)
    if name == "cvt13":
        return CvT13(num_classes, 0.1 if model_drop_path is None else model_drop_path)
    raise ValueError(f"Unknown model: {name}")

def build_model(name):
    return create_model(name, NUM_CLASSES, ARCH, DROP_PATH_MAX, MODEL_DROP_PATH, FC_DROPOUT)

for name in ARCHS:
    print(f"{name:<20} {sum(p.numel() for p in build_model(name).parameters()) / 1e6:6.2f}M tham số")


# Notebook cell 12
class EMA:
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for ema_value, value in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_value.dtype.is_floating_point:
                ema_value.lerp_(value, 1 - decay)
            else:
                ema_value.copy_(value)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model):
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]


def warmup_cosine(total_steps, warmup_steps):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def one_cycle(total_steps):
    up = max(1, round(ONE_CYCLE_UP * total_steps))

    def factor(step):
        if step < up:                                        # max/10 -> max
            return 0.1 + 0.9 * 0.5 * (1 - math.cos(math.pi * step / up))
        progress = min(1.0, (step - up) / max(1, total_steps - up))
        return 1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * progress))   # max -> ~0
    return factor


def mix_batch(x, y):
    # Trả về ảnh đã trộn, nhãn thứ hai và tỉ lệ lam của nhãn thứ nhất
    other = torch.randperm(len(y), device=y.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        return lam * x + (1 - lam) * x[other], y[other], lam
    lam = float(np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA))
    height, width = x.shape[-2:]
    h, w = int(height * math.sqrt(1 - lam)), int(width * math.sqrt(1 - lam))
    cy, cx = random.randrange(height), random.randrange(width)
    top, bottom = max(0, cy - h // 2), min(height, cy + h // 2)
    left, right = max(0, cx - w // 2), min(width, cx + w // 2)
    mixed = x.clone()
    mixed[..., top:bottom, left:right] = x[other][..., top:bottom, left:right]
    return mixed, y[other], 1 - (bottom - top) * (right - left) / (height * width)


def sam_second_pass(model, base, x, compute_loss, scaler):
    # Vào: grad (đã scale) tại w. Ra: grad tại w + eps, w được trả lại. Hệ số scale triệt tiêu trong eps.
    params = [p for p in base.parameters() if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in params]))
    if not torch.isfinite(norm):
        return                                               # giữ grad inf để scaler bỏ qua bước này
    with torch.no_grad():
        eps = [p.grad * (SAM_RHO / (norm + 1e-12)) for p in params]
        torch._foreach_add_(params, eps)
    base.zero_grad(set_to_none=True)
    norms = [m for m in base.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.momentum = 0.0                                     # lượt thứ hai không cập nhật thống kê BN
    with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
        loss = compute_loss(model(x))
    scaler.scale(loss).backward()
    for m, momentum in zip(norms, momenta):
        m.momentum = momentum
    with torch.no_grad():
        torch._foreach_sub_(params, eps)


def lr_find(base, loader, criterion):
    # LR range test trên bản sao: tăng LR theo cấp số nhân, lấy LR ở loss thấp nhất rồi chia 10.
    probe = copy.deepcopy(base).train()
    runner = nn.DataParallel(probe) if n_gpus > 1 else probe
    optimizer = torch.optim.AdamW(param_groups(probe), lr=LR_FIND_MIN)
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)
    total = LR_FIND_EPOCHS * len(loader)
    rows, smooth, best_loss, best_lr, step = [], 0.0, float("inf"), LR_FIND_MIN, 0
    while step < total:
        for x, y in loader:
            lr = LR_FIND_MIN * (LR_FIND_MAX / LR_FIND_MIN) ** (step / max(1, total - 1))
            for group in optimizer.param_groups:
                group["lr"] = lr
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss = criterion(runner(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            smooth = 0.9 * smooth + 0.1 * loss.item()
            corrected = smooth / (1 - 0.9 ** step)
            rows.append(dict(step=step, lr=lr, loss=loss.item(), smoothed=corrected))
            if step > 10 and corrected < best_loss:
                best_loss, best_lr = corrected, lr
            if not math.isfinite(corrected) or (step > 10 and corrected > 4 * best_loss) or step >= total:
                step = total
                break
    return min(3e-3, max(1e-4, best_lr / 10)), rows


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
            all_logits.append(model(x).float().cpu())
        all_targets.append(y)
    return torch.cat(all_logits), torch.cat(all_targets)


def metrics(logits, targets, mask=None):
    if mask is not None:
        mask = torch.as_tensor(mask)
        logits, targets = logits[mask], targets[mask]
    predictions = logits.argmax(dim=1)
    confusion = torch.bincount(NUM_CLASSES * targets + predictions,
                               minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    matrix = confusion.double()
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    present = matrix.sum(1) > 0
    return {
        "accuracy": (matrix.diag().sum() / matrix.sum()).item(),
        "macro_f1": f1[present].mean().item(),
        "loss": F.cross_entropy(logits, targets).item(),
    }, confusion


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


test_domains = domains[splits["test"]]


def fit(name, seed, data):
    set_seed(seed)
    base = build_model(VARIANTS[name][0]).to(device, memory_format=torch.channels_last)
    model = nn.DataParallel(base) if n_gpus > 1 else base
    ema = EMA(base, EMA_DECAY)
    two_phase = SCHEDULE == "two_phase"
    lengths = (PHASE1_EPOCHS, PHASE2_EPOCHS) if two_phase else (EPOCHS,)
    if SMOKE:
        lengths = (1,) * len(lengths)
    epochs = sum(lengths)
    steps = len(data["train"])
    optimizer = torch.optim.AdamW(param_groups(base), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(lengths[0] * steps, max(1, (0 if SMOKE else WARMUP_EPOCHS) * steps)))
    phase, max_lr = 1, LEARNING_RATE
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(variant_train(name)), device=device),
                                    label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)
    checkpoint = out / f"{name}-seed{seed}.pt"
    best = (-1.0, 0)
    history = []
    if cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        if two_phase and epoch == lengths[0] + 1:
            # Pha 2: nạp best EMA của pha 1, dò LR, optimizer và EMA mới, one-cycle
            base.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
            max_lr, found = lr_find(base, data["train"], criterion)
            write_csv(out / f"lrfinder-{name}-seed{seed}.csv", found)
            print(f"Pha 2: nạp best epoch {best[1]} (val_f1={best[0]:.4f}); max_lr={max_lr:.2e}", flush=True)
            ema = EMA(base, EMA_DECAY)
            optimizer = torch.optim.AdamW(param_groups(base), lr=max_lr)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, one_cycle(lengths[1] * steps))
            scaler = torch.amp.GradScaler(device.type, enabled=cuda)
            phase = 2
        use_sam = SAM and (phase == 1 if two_phase else SMOKE or epoch > epochs - SAM_LAST_EPOCHS)
        epoch_started = time.perf_counter()
        model.train()
        objective = torch.zeros((), device=device)
        seen = 0
        for x, y in data["train"]:
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            if MIX:
                x, y_other, lam = mix_batch(x, y)

            def compute_loss(logits):
                if not MIX:
                    return criterion(logits, y)
                return lam * criterion(logits, y) + (1 - lam) * criterion(logits, y_other)

            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss = compute_loss(model(x))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if use_sam:
                sam_second_pass(model, base, x, compute_loss, scaler)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(base)
            objective += loss.detach() * len(y)
            seen += len(y)
        train_scores, _ = metrics(*predict(ema.module, data["train_eval"]))
        val_scores, _ = metrics(*predict(ema.module, data["val"]))
        test_scores, _ = metrics(*predict(ema.module, data["test"]))   # chỉ để vẽ, không dùng để chọn
        history.append(dict(
            model=name, seed=seed, epoch=epoch, phase=phase, lr=optimizer.param_groups[0]["lr"],
            train_objective=objective.item() / seen,
            **{f"train_{k}": v for k, v in train_scores.items()},
            **{f"val_{k}": v for k, v in val_scores.items()},
            **{f"test_{k}": v for k, v in test_scores.items()},
            epoch_seconds=time.perf_counter() - epoch_started,
        ))
        write_csv(out / f"history-{name}-seed{seed}.csv", history)
        print(f"{name:<9} seed={seed} epoch={epoch:03d} train_acc={train_scores['accuracy']:.3f} "
              f"val_acc={val_scores['accuracy']:.3f} val_f1={val_scores['macro_f1']:.3f} "
              f"({history[-1]['epoch_seconds']:.0f}s)", flush=True)
        if val_scores["macro_f1"] > best[0]:
            best = (val_scores["macro_f1"], epoch)
            torch.save({"model": name, "classes": classes, "mean": MEAN, "std": STD,
                        "crop_size": CROP_SIZE, "split_fingerprint": fingerprint,
                        "state_dict": ema.module.state_dict(), "val_macro_f1": best[0],
                        "epoch": epoch}, checkpoint)
        publish_backup(epoch)
        if not (two_phase or SAM or MIX) and epoch - best[1] >= PATIENCE:
            print(f"Early stop ở epoch {epoch}; best epoch {best[1]}", flush=True)
            break
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started

    base.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    if cuda:
        torch.cuda.synchronize()
    infer_started = time.perf_counter()
    logits, targets = predict(base, data["test"])
    infer_seconds = time.perf_counter() - infer_started
    _, val_confusion = metrics(*predict(base, data["val"]))
    val_f1 = 2 * val_confusion.diag() / (val_confusion.sum(0) + val_confusion.sum(1)).clamp_min(1)
    row = {"model": name, "seed": seed, "best_epoch": best[1], "val_macro_f1": best[0],
           "train_images": len(variant_train(name)), "val_accuracy": history[best[1] - 1]["val_accuracy"],
           "train_accuracy": history[best[1] - 1]["train_accuracy"],
           "train_macro_f1": history[best[1] - 1]["train_macro_f1"]}
    for slice_name, mask in (("", None), ("default_", test_domains == "default"),
                             ("real_world_", test_domains == "real_world")):
        scores, confusion = metrics(logits, targets, mask)
        if mask is None:
            full_confusion = confusion
        row.update({f"test_{slice_name}{k}": v for k, v in scores.items()})
    row.update({f"val_f1_{c}": val_f1[class_index[c]].item() for c in ("clothing", "newspaper")})
    row.update(parameters=sum(p.numel() for p in base.parameters()), train_minutes=seconds / 60,
               test_images_per_second=len(targets) / infer_seconds, checkpoint=checkpoint.name)

    probabilities = logits.softmax(dim=1)
    write_csv(out / f"predictions-{name}-seed{seed}.csv", [
        dict(path=records[i]["rel"], domain=domains[i],
             y_true=classes[t], y_pred=classes[p], confidence=c, correct=bool(t == p))
        for i, t, p, c in zip(splits["test"], targets.tolist(), probabilities.argmax(1).tolist(),
                              probabilities.max(1).values.tolist())
    ])
    return row, full_confusion, logits.argmax(dim=1), history

# Notebook cell 13
assert EPOCHS == PATIENCE == 100 and TRAIN_SEEDS == (777,) and not ARCH
seeds = TRAIN_SEEDS[:1] if SMOKE else TRAIN_SEEDS
config = dict(
    manifest=str(manifest_path), train_extras=TRAIN_EXTRAS,
    class_weighting=CLASS_WEIGHTING, stage=STAGE, variants=VARIANTS,
    classes=classes, split_seed=SPLIT_SEED, split_ratios=SPLIT_RATIOS,
    split_fingerprint=fingerprint, split_sizes={k: len(v) for k, v in splits.items()},
    excluded=dict(excluded), near_dup_bits=NEAR_DUP_BITS, near_dup_pairs=len(near_pairs),
    models=MODELS, train_seeds=seeds, epochs=1 if SMOKE else EPOCHS, arch=sorted(ARCH), drop_path_max=DROP_PATH_MAX, model_drop_path=MODEL_DROP_PATH, fc_dropout=FC_DROPOUT, schedule=SCHEDULE, sam=SAM, sam_rho=SAM_RHO, sam_last_epochs=SAM_LAST_EPOCHS,
    mix=MIX, mixup_alpha=MIXUP_ALPHA, cutmix_alpha=CUTMIX_ALPHA,
    phase_epochs=(PHASE1_EPOCHS, PHASE2_EPOCHS), one_cycle_up=ONE_CYCLE_UP, warmup_epochs=WARMUP_EPOCHS,
    batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    label_smoothing=LABEL_SMOOTHING, ema_decay=EMA_DECAY, crop_size=CROP_SIZE,
    crop_scale=CROP_SCALE, random_erasing=RANDOM_ERASING, mean=MEAN, std=STD,
    gpus=n_gpus, smoke=SMOKE, platform="colab-cli", environment=environment,
)
(out / "run-config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

results, histories, matrices, predictions = [], [], {}, {}
test_targets = torch.as_tensor(labels[splits["test"]])
for seed in seeds:
    for name in MODELS:
        # Loader mới cho mỗi model: cùng seed → cùng thứ tự batch và cùng augmentation
        row, confusion, predicted, history = fit(name, seed, loaders(seed, variant_train(name)))
        results.append(row)
        histories.extend(history)
        matrices[name, seed] = confusion
        predictions[name, seed] = predicted
        write_csv(out / "results.csv", results)
        write_csv(out / "history.csv", histories)
        print(f"→ {name} seed={seed}: test_acc={row['test_accuracy']:.4f} "
              f"real_world_acc={row['test_real_world_accuracy']:.4f} "
              f"({row['train_minutes']:.1f} phút)", flush=True)

# Notebook cell 15
def mean_std(values):
    values = [100 * v for v in values]
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


summary = []
for name in MODELS:
    rows = [r for r in results if r["model"] == name]
    entry = {"model": name, "runs": len(rows)}
    for key in ("train_accuracy", "train_macro_f1", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_default_accuracy",
                "test_real_world_accuracy", "test_real_world_macro_f1"):
        entry[f"{key}_pct"], entry[f"{key}_std"] = mean_std([r[key] for r in rows])
    entry.update(train_images=rows[0]["train_images"], parameters=rows[0]["parameters"],
                 train_minutes=mean(r["train_minutes"] for r in rows),
                 best_epoch=mean(r["best_epoch"] for r in rows),
                 test_images_per_second=mean(r["test_images_per_second"] for r in rows))
    summary.append(entry)
write_csv(out / "summary.csv", summary)

print("SMOKE · điểm minh họa" if SMOKE else f"Benchmark · test giữ riêng · split {fingerprint}")
print(f"{'model':<9} {'val F1':>13} {'test acc':>13} {'test F1':>13} {'default acc':>13} "
      f"{'real_world acc':>15} {'params':>8} {'phút':>6}")
for e in summary:
    cell = lambda k: f"{e[k + '_pct']:6.2f}±{e[k + '_std']:4.2f}"
    print(f"{e['model']:<9} {cell('val_macro_f1'):>13} {cell('test_accuracy'):>13} "
          f"{cell('test_macro_f1'):>13} {cell('test_default_accuracy'):>13} "
          f"{cell('test_real_world_accuracy'):>15} {e['parameters'] / 1e6:7.1f}M "
          f"{e['train_minutes']:6.1f}")

ranked = sorted(summary, key=lambda e: -e["val_macro_f1_pct"])
chosen = ranked[0]
for e in ranked[1:]:
    if chosen["val_macro_f1_pct"] - e["val_macro_f1_pct"] < 0.5 and e["parameters"] < chosen["parameters"]:
        chosen = e
if STAGE == "ablation":
    base_f1 = next(e for e in summary if e["model"] == "core")["val_macro_f1_pct"]
    print("\nΔ val macro-F1 so với core (nhiễu 1 seed cỡ ±1 điểm, chênh nhỏ hơn thế chưa kết luận được):")
    for e in summary:
        print(f"  {e['model']:<10} {e['val_macro_f1_pct'] - base_f1:+.2f} pp")
else:
    print(f"\nBackbone đề xuất (theo validation): {chosen['model']}")

lookup = {(r["model"], r["seed"]): r for r in results}
comparisons = []
for a, b in itertools.combinations(MODELS, 2):
    row = {"model": b, "reference": a, "runs": len(seeds)}
    for metric in ("test_accuracy", "test_macro_f1", "test_real_world_accuracy"):
        deltas = [100 * (lookup[b, s][metric] - lookup[a, s][metric]) for s in seeds]
        row[f"delta_{metric}_pp"] = mean(deltas)
        row[f"delta_{metric}_std"] = stdev(deltas) if len(deltas) > 1 else 0.0
        row[f"wins_{metric}"] = sum(d > 0 for d in deltas)
    p_values = []
    for s in seeds:
        right_a = predictions[a, s] == test_targets
        right_b = predictions[b, s] == test_targets
        only_b, only_a = int((right_b & ~right_a).sum()), int((right_a & ~right_b).sum())
        p_values.append(binomtest(only_b, only_b + only_a).pvalue if only_a + only_b else 1.0)
    row["mcnemar_p_per_seed"] = " ".join(f"{p:.3g}" for p in p_values)
    comparisons.append(row)
if comparisons:   # một model thì không có cặp nào; dùng merge_benchmark.py để so giữa các version
    write_csv(out / "comparisons.csv", comparisons)
for c in comparisons:
    print(f"{c['model']} vs {c['reference']}: Δacc={c['delta_test_accuracy_pp']:+.2f}±"
          f"{c['delta_test_accuracy_std']:.2f} pp, thắng {c['wins_test_accuracy']}/{c['runs']} seed, "
          f"Δreal_world={c['delta_test_real_world_accuracy_pp']:+.2f} pp, McNemar p: {c['mcnemar_p_per_seed']}")

# Notebook cell 16
# Learning curves: trung bình qua seed, dải mờ = min–max
fig, axes = plt.subplots(len(MODELS), 3, figsize=(15, 3.3 * len(MODELS)), squeeze=False)
for row_axes, name in zip(axes, MODELS):
    for ax, metric in zip(row_axes, ("loss", "accuracy", "macro_f1")):
        for split, color in (("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:green")):
            curves = np.array([[h[f"{split}_{metric}"] for h in histories
                                if h["model"] == name and h["seed"] == s] for s in seeds])
            epochs_axis = np.arange(1, curves.shape[1] + 1)
            ax.plot(epochs_axis, curves.mean(0), color=color, label=split)
            ax.fill_between(epochs_axis, curves.min(0), curves.max(0), color=color, alpha=0.2)
        ax.set(title=f"{name} · {metric}", xlabel="Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "learning-curves.png", dpi=140)
plt.show()
plt.close(fig)

# Benchmark: tổng / default / real_world, kèm số tham số
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
keys = [("test_accuracy", "tổng"), ("test_default_accuracy", "default"),
        ("test_real_world_accuracy", "real_world")]
width = 0.25
for k, (key, label) in enumerate(keys):
    positions = np.arange(len(summary)) + (k - 1) * width
    axes[0].bar(positions, [e[f"{key}_pct"] for e in summary], width,
                yerr=[e[f"{key}_std"] for e in summary], capsize=3, label=label)
axes[0].set_xticks(range(len(summary)), [e["model"] for e in summary])
low = min(e["test_real_world_accuracy_pct"] for e in summary)
axes[0].set(ylabel="Test accuracy (%)", title="Accuracy theo domain · mean ± std", ylim=(max(0, low - 10), 100))
axes[0].legend()
axes[1].scatter([e["parameters"] / 1e6 for e in summary], [e["test_macro_f1_pct"] for e in summary], s=60)
for e in summary:
    axes[1].annotate(e["model"], (e["parameters"] / 1e6, e["test_macro_f1_pct"]),
                     textcoords="offset points", xytext=(6, 4))
axes[1].set(xlabel="Triệu tham số", ylabel="Test macro-F1 (%)", title="Kích thước và kết quả")
axes[1].grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out / "benchmark.png", dpi=140)
plt.show()
plt.close(fig)

# F1 từng lớp (trung bình seed), sắp theo backbone được chọn
class_rows, f1_by_model = [], {}
for name in MODELS:
    per_seed = []
    for s in seeds:
        matrix = matrices[name, s].double()
        tp = matrix.diag()
        precision = tp / matrix.sum(0).clamp_min(1)
        recall = tp / matrix.sum(1).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        per_seed.append(f1.numpy())
        class_rows.extend(dict(model=name, seed=s, class_name=c, precision=precision[i].item(),
                               recall=recall[i].item(), f1=f1[i].item(), support=int(matrix[i].sum()))
                          for i, c in enumerate(classes))
    f1_by_model[name] = 100 * np.mean(per_seed, axis=0)
write_csv(out / "per-class.csv", class_rows)
order = np.argsort(f1_by_model[chosen["model"]])
fig, ax = plt.subplots(figsize=(10, 10))
height = 0.8 / len(MODELS)
for k, name in enumerate(MODELS):
    ax.barh(np.arange(NUM_CLASSES) + k * height, f1_by_model[name][order], height, label=name)
ax.set_yticks(np.arange(NUM_CLASSES) + 0.4 - height / 2, [classes[i] for i in order], fontsize=8)
ax.set(xlabel="F1 (%)", title="F1 từng lớp · trung bình các seed")
ax.legend()
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
fig.savefig(out / "class-f1.png", dpi=140)
plt.show()
plt.close(fig)

# Ma trận nhầm lẫn chuẩn hóa theo hàng của backbone được chọn (cộng mọi seed) + cặp nhầm nhiều nhất
total = sum(matrices[chosen["model"], s] for s in seeds).double()
normalized = (total / total.sum(1, keepdim=True).clamp_min(1)).numpy()
fig, ax = plt.subplots(figsize=(13, 12))
ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(NUM_CLASSES), classes, rotation=90, fontsize=7)
ax.set_yticks(range(NUM_CLASSES), classes, fontsize=7)
ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", title=f"Ma trận nhầm lẫn · {chosen['model']} · cộng {len(seeds)} seed")
fig.tight_layout()
fig.savefig(out / "confusion-matrix.png", dpi=140)
plt.show()
plt.close(fig)

off_diagonal = total.clone()
off_diagonal.fill_diagonal_(0)
values, flat = off_diagonal.flatten().topk(10)
confused = [dict(true=classes[i // NUM_CLASSES], predicted=classes[i % NUM_CLASSES], count=int(v))
            for v, i in zip(values.tolist(), flat.tolist()) if v > 0]
if confused:
    write_csv(out / "confused-pairs.csv", confused)
print(f"Cặp nhầm nhiều nhất của {chosen['model']} (cộng {len(seeds)} seed):")
for c in confused:
    print(f"  {c['true']:<28} → {c['predicted']:<28} {c['count']}")
# Tổng quan train / val / test tại epoch được chọn
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, metric in zip(axes, ("accuracy", "macro_f1")):
    for k, split in enumerate(("train", "val", "test")):
        key = f"{split}_{metric}"
        values = [e[f"{key}_pct"] for e in summary]
        bars = ax.bar(np.arange(len(summary)) + (k - 1) * 0.27, values, 0.27,
                      yerr=[e[f"{key}_std"] for e in summary], capsize=3, label=split)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(range(len(summary)), [f"{e['model']}\n{e['train_images']} ảnh train" for e in summary])
    ax.set(title=f"Train / val / test · {metric}", ylabel="%", ylim=(0, 108))
    ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=140)
plt.show()
plt.close(fig)


with (out / "history-resnet50-seed777.csv").open() as stream:
    complete_history = list(csv.DictReader(stream))
assert len(complete_history) == 100 and int(complete_history[-1]["epoch"]) == 100
assert (out / "results.csv").exists() and (out / "predictions-resnet50-seed777.csv").exists()
(out / "COMPLETE.json").write_text(json.dumps(dict(seed=777, epochs=100, fingerprint=fingerprint)))
publish_backup(100, done=True)
print("WASTE30_RUN_COMPLETE", flush=True)
