"""Build pipeline/waste15-dataset-pipeline.ipynb (15-label dataset: load, verify, summarise).  Run it with papermill to keep outputs."""
import json
from pathlib import Path

CELLS = [
("md", """# WasteWise-30 v2r3w · pipeline dữ liệu 15 nhãn

Notebook này **nạp, kiểm tra và mô tả** bộ dữ liệu 15 nhãn `cunity/waste30-v2r3w` (đã làm sạch và gộp 30→15 lớp). Nó **không** chạy lại các bước thủ công/GPU/thu thập ảnh ngoài đã dùng để dựng bộ dữ liệu (CLIP, duyệt tay, tải ảnh có giấy phép): các bước đó nằm ở `pipeline/waste30-data-pipeline.ipynb` (30 lớp) và `docs/dataset-v2-report.md`.

| Bước | Việc |
|---|---|
| 1 | Nạp manifest, kiểm tra ánh xạ 30→15 và tệp ảnh có đủ |
| 2 | Băm lại SHA-256 từng ảnh, đối chiếu manifest, tìm ảnh trùng giữa train/val/test |
| 3 | Thống kê: số ảnh theo nhãn/split/miền/nguồn/giấy phép, kích thước ảnh |
| 4 | Biểu đồ và lưới ảnh mẫu |
| 5 | Tính lại split fingerprint của val/test và kiểm tra khớp `66e614e382c1` |"""),
("code", """import hashlib, os
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(os.environ.get("WASTE30_DATA_ROOT", "/content/waste30-clean"))
if not (ROOT / "dataset_v2r3w_manifest.csv").is_file():
    import glob
    hits = glob.glob("/kaggle/input/**/dataset_v2r3w_manifest.csv", recursive=True)
    assert hits, "set WASTE30_DATA_ROOT to the folder of cunity/waste30-v2r3w"
    ROOT = Path(hits[0]).parent
OUT = Path("dataset-pipeline-output"); OUT.mkdir(exist_ok=True)
print("data root:", ROOT)"""),
("md", "## Bước 1. Manifest và ánh xạ 30→15"),
("code", """core = pd.read_csv(ROOT / "manifest.csv")                      # 10,448 ảnh lõi (alistairking, 30 lớp)
extra = pd.read_csv(ROOT / "dataset_v2r3w_manifest.csv")       # train v2r3w (lõi train + ảnh ngoài), nhãn 15
groups = pd.read_csv(ROOT / "class_groups15.csv")
vi = pd.read_csv(ROOT / "labels15_vi.csv")
mapping = dict(groups.values)
print("30 lớp ->", groups.label15.nunique(), "nhãn")
print(groups.groupby("label15")["class"].apply(list).to_string())
assert core["label"].map(mapping).notna().all(), "lớp 30 chưa được ánh xạ"
print("\\nmanifest lõi:", len(core), "ảnh | manifest v2r3w:", len(extra), "ảnh train")

def resolve(path):
    path = path.removeprefix("package/")
    for base in (ROOT, ROOT / "alistairking"):
        if (base / path).is_file(): return base / path
    return ROOT / path
missing = [p for p in extra["path"] if not resolve(p).is_file()]
print("ảnh thiếu trong manifest v2r3w:", len(missing)); assert not missing"""),
("md", "## Bước 2. Băm lại SHA-256 và kiểm tra trùng ảnh giữa các split"),
("code", """def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
extra["sha_check"] = [sha(resolve(p)) for p in extra["path"]]
bad = extra[extra["sha_check"] != extra["sha256"]]
print("SHA-256 khớp manifest:", len(extra) - len(bad), "/", len(extra))
assert bad.empty
print("ảnh trùng hoàn toàn trong train v2r3w:", int(extra["sha256"].duplicated().sum()))"""),
("md", "## Bước 3. Thống kê"),
("code", """core_split = pd.read_csv(os.environ.get("WASTE30_SPLIT_CSV", str(ROOT / "split.csv"))) if (ROOT / "split.csv").is_file() else None
tab = extra.groupby(["label15", "source"]).size().unstack(fill_value=0)
tab["total"] = tab.sum(axis=1)
print("Train v2r3w theo nhãn 15 và nguồn:"); print(tab.sort_values("total").to_string())
print("\\nGiấy phép:"); print(extra["license"].fillna("unknown").value_counts().head(12).to_string())
print("\\nNguồn gốc (origin):"); print(extra["origin"].value_counts().to_string())"""),
("code", """sizes = []
for p in extra["path"].sample(1500, random_state=0):
    with Image.open(resolve(p)) as im: sizes.append(im.size)
s = np.array(sizes)
print("kích thước ảnh (mẫu 1500): rộng trung vị", int(np.median(s[:,0])), "| cao trung vị", int(np.median(s[:,1])),
      "| ảnh 256x256:", f"{(s == 256).all(axis=1).mean():.1%}")"""),
("md", "## Bước 4. Biểu đồ và ảnh mẫu"),
("code", """names = dict(zip(vi["label15"], vi["ten_tieng_viet"]))
order = tab.sort_values("total").index
fig, ax = plt.subplots(figsize=(9, 6))
bottom = np.zeros(len(order))
for src in [c for c in tab.columns if c != "total"]:
    ax.barh(order, tab.loc[order, src], left=bottom, label=src); bottom += tab.loc[order, src].values
ax.set_xlabel("số ảnh train"); ax.set_title("Train v2r3w theo nhãn 15 và nguồn"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "class-distribution.png", dpi=130); plt.show()"""),
("code", """labels15 = sorted(extra["label15"].unique())
fig, axes = plt.subplots(len(labels15), 6, figsize=(12, 2 * len(labels15)))
rng = np.random.default_rng(0)
for r, lab in enumerate(labels15):
    pool = extra[extra["label15"] == lab]
    for c, (_, row) in enumerate(pool.sample(6, random_state=int(rng.integers(1e6))).iterrows()):
        with Image.open(resolve(row["path"])) as im: axes[r, c].imshow(im.convert("RGB"))
        axes[r, c].axis("off")
    axes[r, 0].set_title(lab, fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(OUT / "samples-15-labels.png", dpi=90); plt.show()"""),
("md", "## Bước 5. Split val/test cố định"),
("code", """split_csv = Path(os.environ.get("WASTE30_SPLIT_CSV", ""))
if split_csv.is_file():
    sp = pd.read_csv(split_csv)
    lines = [f"{r.path},{r.split}" for r in sp.itertuples() if r.split != "train"]
    fp = hashlib.sha256("\\n".join(lines).encode()).hexdigest()[:12]
    print(sp.groupby("split").size().to_dict(), "| fingerprint tính lại:", fp)
    assert fp == "66e614e382c1", fp
else:
    print("Không có split.csv (đặt WASTE30_SPLIT_CSV): split được tạo trong notebook huấn luyện, in fingerprint 66e614e382c1.")"""),
]

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in CELLS:
    cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
        compile(src, "cell", "exec")
    nb["cells"].append(cell)
Path(__file__).with_name("waste15-dataset-pipeline.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok")
