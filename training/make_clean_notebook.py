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
- **367 ảnh alistairking đưa lại, chỉ dùng cho train** (soát tay, nhãn đúng, vật rõ): `stylized` 153 ảnh vẽ/render/trang báo số, `worn` 182 ảnh quần áo đang mặc **đã cắt lấy phần áo, bỏ mặt** (`scripts/crop_worn.py`), `restored` 32 ảnh giá/chồng quần áo.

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
    lambda p: p.name == "manifest.csv" and (p.parent / "dataset-metadata.json").is_file(), "manifest.csv")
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

nb["metadata"]["kaggle"]["isInternetEnabled"] = False
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
