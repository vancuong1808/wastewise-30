import json
import sys

src, dst = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)
    if cells[i]["cell_type"] == "code":
        cells[i]["outputs"] = []
        cells[i]["execution_count"] = None


def sub(i, old, new):
    text = get(i)
    assert text.count(old) == 1, (i, old)
    put(i, text.replace(old, new))


# 0. Intro
put(0, """# waste30-clean-resnet

Pipeline **Recyclable and Household Waste Classification** (30 lớp) trên **bộ đã làm sạch**:
- **7.966 ảnh alistairking** còn lại sau khi loại ảnh trùng, ảnh trùng khác nhãn, ảnh không có vật, minh họa, người mặc đồ… (`scripts/clean_waste30.py`, soát tay).
- **2.116 ảnh ngoài** đã duyệt (WasteNet v3, RealWaste, Open Images, Commons, clothing CC0…), **chỉ dùng cho train**.
- **366 ảnh alistairking đưa lại, chỉ dùng cho train** (soát tay, nhãn đúng, vật rõ): `stylized` 153 ảnh vẽ/render/trang báo số, `worn` 181 ảnh quần áo đang mặc **đã cắt lấy phần áo, bỏ mặt** (`scripts/crop_worn.py`), `restored` 32 ảnh giá/chồng quần áo.

Mục tiêu notebook:
1. **Chia split** theo nhóm ảnh: val/test **chỉ lấy từ alistairking**, phân tầng theo lớp × domain; ảnh ngoài luôn ở train.
2. **Chốt tiền xử lý và augmentation** dùng chung cho mọi model về sau.
3. **Benchmark ResNet-18/34/50 tự viết**, train từ đầu, cùng recipe, cùng split, 3 seed.

Chạy trên Kaggle: **Add Input** → gắn dataset **`waste30-clean`** (bộ hoàn chỉnh, sinh bởi `src/build_train_manifest.py` của WasteWise-30) → **Accelerator: GPU T4 x2** → **Save & Run All**. Để `MANIFEST_PATH = None` để notebook tự tìm.

Ablation: `TRAIN_EXTRAS` chọn nhóm ảnh chỉ-train được dùng (`external`, `stylized`, `worn`, `restored`). Bỏ bớt nhóm nào thì val/test **vẫn y nguyên** (cùng fingerprint), nên so sánh trực tiếp được.

Chọn backbone theo **validation macro-F1**. Test chỉ dùng để báo cáo.
""")

# 1. Config
sub(1, 'DATA_PATH = None            # Thư mục chứa 30 lớp; None = tự tìm trong /kaggle/input\n',
    'MANIFEST_PATH = os.environ.get("WASTE30_MANIFEST")    # manifest.csv của waste30-clean-external; None = tự tìm\n'
    'ALISTAIRKING_PATH = os.environ.get("WASTE30_ALISTAIRKING")  # Thư mục 30 lớp gốc; None = tự tìm\n'
    'TRAIN_EXTRAS = ("external", "stylized", "worn", "restored")  # nhóm chỉ-train; () = chỉ alistairking sạch\n'
    'CLASS_WEIGHTING = "sqrt_inv"  # "none" | "sqrt_inv": trọng số loss ∝ 1/sqrt(số ảnh train của lớp)\n')
sub(1, 'DOMAINS = ("default", "real_world")\n',
    'DOMAINS = ("default", "real_world")   # domain của alistairking; ảnh chỉ-train: external/stylized/worn/restored\n')
sub(1, '"waste30-resnet-baselines" + ("-smoke" if SMOKE else "")',
    '"waste30-clean-resnet" + ("-" + "+".join(TRAIN_EXTRAS) if TRAIN_EXTRAS else "-core") + ("-smoke" if SMOKE else "")')

# 2. Data check markdown
put(2, """## 1. Đọc dữ liệu từ manifest

`manifest.csv` có một dòng cho mỗi ảnh dùng được: `path` (tương đối so với thư mục chứa manifest), `root`, `label` (nhãn đã sửa), `domain`, `group_id`, `split_policy` (`train_only` với ảnh ngoài), nguồn và giấy phép.

Đọc toàn bộ ảnh một lần vào RAM dạng `uint8` 256×256 (~10.000 × 192 KB ≈ 1,9 GB). Ảnh ngoài không vuông được **resize cạnh ngắn về 256 rồi cắt giữa**, không bóp méo tỉ lệ.

Với mỗi ảnh, notebook ghi lại:
- **kích thước và chế độ màu gốc**;
- **SHA-256 trên pixel RGB**: bắt ảnh trùng hoàn toàn còn sót;
- **dHash 64 bit**: bắt ảnh gần trùng còn sót.
""")

# 3. Load
put(3, '''IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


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
print(f"\\n{'class':<28}" + "".join(f"{d:>11}" for d in all_domains) + f"{'tổng':>7}")
for label, name in enumerate(classes):
    c = [counts[label, d] for d in all_domains]
    print(f"{name:<28}" + "".join(f"{v:>11}" for v in c) + f"{sum(c):>7}")
''')

# 4. Split markdown
put(4, """## 2. Kiểm tra trùng còn sót và khóa split

Bộ đã làm sạch đã loại trùng, nhưng notebook vẫn kiểm tra lại để split không bị rò rỉ:
- **Trùng hoàn toàn** (cùng SHA-256): cùng nhãn giữ một ảnh (ưu tiên ảnh alistairking); khác nhãn loại cả nhóm.
- **Gần trùng** (dHash Hamming ≤ `NEAR_DUP_BITS`) và **cùng `group_id`**: gom thành cụm, cả cụm vào cùng một split.
- **Split chỉ chia phần lõi alistairking** (`default`, `real_world`): **70/15/15**, phân tầng theo **lớp × domain** (60 tầng). Ảnh chỉ-train không tham gia bước này.
- **Ảnh chỉ-train** (`TRAIN_EXTRAS`) cộng vào train, **trừ** ảnh trùng/gần trùng/cùng nhóm với một ảnh val/test: ảnh đó bị bỏ, không kéo ảnh val/test sang train.

Nhờ vậy val/test **không phụ thuộc** vào `TRAIN_EXTRAS`: `split.csv` và **fingerprint của val/test** giống nhau giữa các lần ablation.
""")

put(5, open(__import__('pathlib').Path(__file__).with_name('make_clean_notebook_split_cell.py'), encoding='utf-8').read())

# 6. Samples: add external column pair
sub(6, "fig, axes = plt.subplots(len(shown), 4, figsize=(8, 2.1 * len(shown)), squeeze=False)",
    "show_domains = DOMAINS + tuple(TRAIN_EXTRAS)\n"
    "fig, axes = plt.subplots(len(shown), 2 * len(show_domains), figsize=(4 * len(show_domains), 2.1 * len(shown)),\n"
    "                         squeeze=False)")
sub(6, "for col, domain in enumerate(DOMAINS):", "for col, domain in enumerate(show_domains):")
sub(6, "# Ảnh mẫu: mỗi lớp 2 ảnh default + 2 ảnh real_world (10 lớp ngẫu nhiên)",
    "# Ảnh mẫu: mỗi lớp 2 ảnh cho mỗi domain (10 lớp ngẫu nhiên)")

# 7. Augmentation markdown
sub(7, "Không lật dọc và không dùng focal/class-weighted loss, vì dữ liệu cân bằng 500 ảnh/lớp.",
    "Không lật dọc. Dữ liệu sạch **lệch nhẹ** (train từ ~170 đến ~350 ảnh/lớp), nên loss dùng "
    "**trọng số lớp ∝ 1/√n** (`CLASS_WEIGHTING`), chuẩn hóa để trung bình bằng 1. "
    "Căn bậc hai để bù vừa phải, không đẩy lớp hiếm quá đà. Augmentation chỉ chạy lúc train, không lưu ảnh tăng cường vào dataset.")

# 8. class weights after transforms
sub(8, "eval_rng = random.Random(SPLIT_SEED)",
    '''train_counts = np.bincount(labels[splits["train"]], minlength=NUM_CLASSES)
if CLASS_WEIGHTING == "sqrt_inv":
    weights = 1 / np.sqrt(np.maximum(train_counts, 1))
    CLASS_WEIGHTS = (weights / weights.mean()).tolist()
else:
    CLASS_WEIGHTS = [1.0] * NUM_CLASSES
print("Ảnh train/lớp: min", train_counts.min(), "max", train_counts.max(),
      "| trọng số loss:", f"{min(CLASS_WEIGHTS):.2f}–{max(CLASS_WEIGHTS):.2f}")

eval_rng = random.Random(SPLIT_SEED)''')
sub(8, '''preview = [i for i in splits["train"] if domains[i] == "default"][:2] + \\
          [i for i in splits["train"] if domains[i] == "real_world"][:2]''',
    '''preview = [i for i in splits["train"] if domains[i] == "default"][:2] + \\
          [i for i in splits["train"] if domains[i] == "real_world"][:1] + \\
          [i for i in splits["train"] if train_only[i]][:1]''')

# 11. recipe table
sub(11, "| Loss | Cross-entropy, label smoothing 0,1 | Giảm tự tin thái quá ở các cặp lớp gần nhau |",
    "| Loss | Cross-entropy, label smoothing 0,1, trọng số lớp 1/√n | Giảm tự tin thái quá; bù nhẹ lớp ít ảnh |")

# 12. fit
sub(12, "criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)",
    "criterion = nn.CrossEntropyLoss(weight=torch.tensor(CLASS_WEIGHTS, device=device),\n"
    "                                    label_smoothing=LABEL_SMOOTHING)")
sub(12, 'dict(path=records[i]["path"].relative_to(root).as_posix(), domain=domains[i],',
    'dict(path=records[i]["rel"], domain=domains[i],')

# 13. config
sub(13, "dataset_root=str(root), classes=classes,",
    "manifest=str(manifest_path), train_extras=TRAIN_EXTRAS,\n"
    "    class_weighting=CLASS_WEIGHTING, class_weights=CLASS_WEIGHTS,\n"
    "    train_counts=train_counts.tolist(), classes=classes,")

# ---- Ablation + đường test + biểu đồ tổng quan ----
put(0, get(0) + """
## Hai giai đoạn (`STAGE`)

1. `"ablation"`: ResNet-18, 4 cấu hình ảnh chỉ-train (`core`, `+external`, `+external+stylized`, `full`), cùng val/test.
2. `"benchmark"`: chọn `TRAIN_EXTRAS` theo kết quả giai đoạn 1 rồi chạy ResNet-18/34/50 × 3 seed.

`worn` và `restored` chỉ có ở lớp `clothing`; `stylized` nhiều nhất ở `newspaper`. F1 **validation** của hai lớp này
nằm ở cột `val_f1_clothing`, `val_f1_newspaper` trong `results.csv`. `per-class.csv` tính trên test, chỉ để báo cáo.
Đường test theo epoch **chỉ để theo dõi**: checkpoint và mọi lựa chọn đều dựa trên validation.
""")

# Cấu hình
sub(1, 'TRAIN_EXTRAS = ("external", "stylized", "worn", "restored")  # nhóm chỉ-train; () = chỉ alistairking sạch\n',
    'STAGE = os.environ.get("WASTE30_STAGE", "ablation")   # "ablation" | "benchmark"\n'
    'ALL_EXTRAS = ("external", "stylized", "worn", "restored")\n'
    'TRAIN_EXTRAS = ALL_EXTRAS     # chỉ dùng cho benchmark; () = chỉ alistairking sạch\n'
    'ABLATIONS = {"core": (), "ext": ("external",), "ext+sty": ("external", "stylized"), "full": ALL_EXTRAS}\n'
    'ABLATION_ARCH = "resnet18"\n'
    'ABLATION_SEEDS = (42,)        # tăng lên (42, 123, 777) nếu còn quota GPU\n')
sub(1, 'kaggle = Path("/kaggle/input").is_dir()',
    'assert STAGE in ("ablation", "benchmark"), STAGE\n'
    'if STAGE == "ablation":\n'
    '    TRAIN_EXTRAS, TRAIN_SEEDS = ALL_EXTRAS, ABLATION_SEEDS\n'
    '    VARIANTS = {name: (ABLATION_ARCH, extras) for name, extras in ABLATIONS.items()}\n'
    'else:\n'
    '    VARIANTS = {name: (name, TRAIN_EXTRAS) for name in MODELS}\n'
    'ARCHS = tuple(dict.fromkeys(arch for arch, _ in VARIANTS.values()))\n'
    'MODELS = tuple(VARIANTS)      # nhãn dùng trong bảng và biểu đồ\n'
    'kaggle = Path("/kaggle/input").is_dir()')
sub(1, '"waste30-clean-resnet" + ("-" + "+".join(TRAIN_EXTRAS) if TRAIN_EXTRAS else "-core")',
    '"waste30-clean-resnet-" + STAGE\n    + ("" if STAGE == "ablation" else "-" + ("+".join(TRAIN_EXTRAS) or "core"))')

# Mean/std và tập train_eval chỉ lấy từ ảnh lõi, để mọi cấu hình dùng chung
sub(8, 'train_array = images[splits["train"]]',
    'core_train = [i for i in splits["train"] if not train_only[i]]\ntrain_array = images[core_train]')
sub(8, 'np.array_split(np.arange(len(train_array)), max(1, len(train_array) // 512))',
    'np.array_split(np.arange(len(core_train)), max(1, len(core_train) // 512))')
sub(8, 'MEAN = (pixel_mean / len(splits["train"])).tolist()', 'MEAN = (pixel_mean / len(core_train)).tolist()')
sub(8, 'STD = np.sqrt(pixel_sq / len(splits["train"]) - np.square(MEAN)).tolist()',
    'STD = np.sqrt(pixel_sq / len(core_train) - np.square(MEAN)).tolist()')

start = get(8).index('train_counts = np.bincount')
end = get(8).index('eval_rng = random.Random(SPLIT_SEED)')
put(8, get(8)[:start] + """def variant_train(label):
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

""" + get(8)[end:])
sub(8, 'train_eval_indices = sorted(eval_rng.sample(splits["train"], min(len(splits["train"]), len(splits["val"]))))',
    'train_eval_indices = sorted(eval_rng.sample(core_train, min(len(core_train), len(splits["val"]))))')
sub(8, 'def loaders(seed):', 'def loaders(seed, train_indices):')
sub(8, '"train": make(splits["train"], train_transform, True),', '"train": make(train_indices, train_transform, True),')

sub(10, 'for name in MODELS:\n    print(', 'for name in ARCHS:\n    print(')

# fit
sub(12, 'base = build_model(name).to(device', 'base = build_model(VARIANTS[name][0]).to(device')
sub(12, 'weight=torch.tensor(CLASS_WEIGHTS, device=device)',
    'weight=torch.tensor(class_weights(variant_train(name)), device=device)')
sub(12, 'val_scores, _ = metrics(*predict(ema.module, data["val"]))\n',
    'val_scores, _ = metrics(*predict(ema.module, data["val"]))\n'
    '        test_scores, _ = metrics(*predict(ema.module, data["test"]))   # chỉ để vẽ, không dùng để chọn\n')
sub(12, '**{f"val_{k}": v for k, v in val_scores.items()},',
    '**{f"val_{k}": v for k, v in val_scores.items()},\n'
    '            **{f"test_{k}": v for k, v in test_scores.items()},')
sub(12, 'row = {"model": name, "seed": seed, "best_epoch": best[1], "val_macro_f1": best[0]}',
    'row = {"model": name, "seed": seed, "best_epoch": best[1], "val_macro_f1": best[0],\n'
    '           "train_images": len(variant_train(name)), "val_accuracy": history[best[1] - 1]["val_accuracy"],\n'
    '           "train_accuracy": history[best[1] - 1]["train_accuracy"],\n'
    '           "train_macro_f1": history[best[1] - 1]["train_macro_f1"]}')

# config + vòng chạy
sub(13, 'class_weighting=CLASS_WEIGHTING, class_weights=CLASS_WEIGHTS,\n    train_counts=train_counts.tolist(), ',
    'class_weighting=CLASS_WEIGHTING, stage=STAGE, variants=VARIANTS,\n    ')
sub(13, 'fit(name, seed, loaders(seed))', 'fit(name, seed, loaders(seed, variant_train(name)))')

# Tổng hợp
sub(15, 'for key in ("val_macro_f1", "test_accuracy",', 'for key in ("train_accuracy", "train_macro_f1", "val_accuracy", "val_macro_f1", "test_accuracy",')
sub(15, 'entry.update(parameters=', 'entry.update(train_images=rows[0]["train_images"], parameters=')
start = get(15).index('print(f"\\nBackbone đề xuất')
end = get(15).index('lookup = {(r["model"]')
put(15, get(15)[:start] + """if STAGE == "ablation":
    base_f1 = next(e for e in summary if e["model"] == "core")["val_macro_f1_pct"]
    print("\\nΔ val macro-F1 so với core (nhiễu 1 seed cỡ ±1 điểm, chênh nhỏ hơn thế chưa kết luận được):")
    for e in summary:
        print(f"  {e['model']:<10} {e['val_macro_f1_pct'] - base_f1:+.2f} pp")
else:
    print(f"\\nBackbone đề xuất (theo validation): {chosen['model']}")

""" + get(15)[end:])

# Biểu đồ
sub(16, 'for split, color in (("train", "tab:blue"), ("val", "tab:orange")):',
    'for split, color in (("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:green")):')
put(16, get(16) + """
# Tổng quan train / val / test tại epoch được chọn
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, metric in zip(axes, ("accuracy", "macro_f1")):
    for k, split in enumerate(("train", "val", "test")):
        key = f"{split}_{metric}"
        values = [e[f"{key}_pct"] for e in summary]
        bars = ax.bar(np.arange(len(summary)) + (k - 1) * 0.27, values, 0.27,
                      yerr=[e[f"{key}_std"] for e in summary], capsize=3, label=split)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(range(len(summary)), [f"{e['model']}\\n{e['train_images']} ảnh train" for e in summary])
    ax.set(title=f"Train / val / test · {metric}", ylabel="%", ylim=(0, 108))
    ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=140)
plt.show()
plt.close(fig)
""")

sub(12, 'logits, targets = predict(base, data["test"])\n    infer_seconds = time.perf_counter() - infer_started\n',
    'logits, targets = predict(base, data["test"])\n    infer_seconds = time.perf_counter() - infer_started\n'
    '    _, val_confusion = metrics(*predict(base, data["val"]))\n'
    '    val_f1 = 2 * val_confusion.diag() / (val_confusion.sum(0) + val_confusion.sum(1)).clamp_min(1)\n')
sub(12, '    row.update(parameters=sum(',
    '    row.update({f"val_f1_{c}": val_f1[class_index[c]].item() for c in ("clothing", "newspaper")})\n'
    '    row.update(parameters=sum(')

# ---- Benchmark: mỗi version chạy một model ----
sub(1, 'MODELS = ("resnet18", "resnet34", "resnet50")',
    '# >>> Mỗi version chỉ sửa dòng này: "resnet18" | "resnet34" | "resnet50"\n'
    'MODELS = tuple(os.environ.get("WASTE30_MODELS", "resnet18").split(","))')
sub(1, 'os.environ.get("WASTE30_STAGE", "ablation")', 'os.environ.get("WASTE30_STAGE", "benchmark")')
sub(1, 'else "-" + ("+".join(TRAIN_EXTRAS) or "core"))',
    'else "-" + ("+".join(TRAIN_EXTRAS) or "core") + "-" + "+".join(MODELS))')
sub(15, 'write_csv(out / "comparisons.csv", comparisons)',
    'if comparisons:   # một model thì không có cặp nào; dùng merge_benchmark.py để so giữa các version\n'
    '    write_csv(out / "comparisons.csv", comparisons)')

# ---- Ngân sách train chốt: 80 epoch (warmup 5, giữ như gốc) + early stop ----
# Run 80 epoch trước đây chờ best mới lâu nhất 10 epoch, nên patience 20 không đổi kết quả cũ.
sub(1, "WARMUP_EPOCHS = 5", "WARMUP_EPOCHS = 5\nPATIENCE = 20   # dừng nếu val macro-F1 không lập best mới sau ngần này epoch")
sub(12, '"epoch": epoch}, checkpoint)\n',
    '"epoch": epoch}, checkpoint)\n'
    '        if epoch - best[1] >= PATIENCE:\n'
    '            print(f"Early stop ở epoch {epoch}; best epoch {best[1]}", flush=True)\n'
    '            break\n')

nb["metadata"]["kaggle"]["isInternetEnabled"] = False
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
