# Báo cáo xử lý WaRP cho Dataset v2 (agy-warp)

Ngày hoàn thành: 20/12/2026. Nguồn cục bộ: `E:/cnntention-data/external-warp/` (trích từ `Warp-D` 2.974 khung hình gốc 1920×1080 + nhãn YOLO 28 lớp thay vì cộng trùng `Warp-C`/`Warp-S`). Ảnh đã xử lý lưu tại `E:/cnntention-data/dataset-v2-staging/agy-warp/`; manifest xuất tại `E:/cnntention-data/dataset-v2-staging/agy-warp/manifest.csv` và [decisions/dataset_v2_agy_warp_manifest.csv](../decisions/dataset_v2_agy_warp_manifest.csv).

**Chưa chạy dedup với kho cũ** (dự án trước đây đã có 25 ảnh nguồn WaRP — bước `src/build_dataset_v2.py` sẽ chạy duplicate guard khi gộp). **Không train, không commit/push.**

---

## 1. Xác minh giấy phép & quy tắc chọn lớp

- **Giấy phép (kiểm chứng trực tiếp, không giả định):**
  - Đã đọc `E:/cnntention-data/external-warp/README.md` (ghi trích dẫn bài báo Yudin et al., SSRN 4183424) và `assets/info.txt` (file rỗng, 0 byte). **Trong gói tải về không có file `LICENSE` độc lập.**
  - Giấy phép **CC0: Public Domain** được công bố trên trang Kaggle chính thức của tác giả ([parohod/warp-waste-recycling-plant-dataset](https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset), API metadata version 3, đã kiểm tra ở `waste-dataset-options-v2.md`). Cột `license` trong manifest ghi rõ: `CC0-1.0 (Kaggle v3 metadata; no standalone LICENSE file in archive)`.
- **Quyết định ánh xạ lớp & hậu tố `-full`:**
  - Theo `README.md` của WaRP, hậu tố **`-full` nghĩa là chai còn phồng khí (chưa bị ép dẹp)**, không phải chai chứa đầy nước. Tuy nhiên số lượng crop non-`-full` đủ lớn để đạt đủ giới hạn 250 ảnh/lớp mịn, nên **toàn bộ 1.248 ảnh giữ lại đều là non-`-full` (0 ảnh `-full`)**.
  - **Các lớp WaRP giữ lại:**
    - `detergent-color`, `detergent-transparent`, `detergent-white` → `plastic_detergent_bottles` (`plastic_detergent_bottles`).
    - `bottle-transp`, `bottle-blue`, `bottle-blue5l` → `plastic_water_bottles` (`plastic_bottles`).
    - `bottle-green`, `bottle-dark` → `plastic_soda_bottles` (`plastic_bottles`).
    - `glass-transp`, `glass-dark`, `glass-green` → `glass_beverage_bottles` (`glass_bottles`).
    - `cans` → `aluminum_soda_cans` (`metal_cans`).
  - **Các lớp WaRP chủ động loại bỏ:**
    - `juice-cardboard`, `milk-cardboard` (**250 ảnh bị loại sau duyệt mắt**): thực tế là vỏ hộp sữa/nước trái cây Tetra Pak ghép đa lớp (giấy + nhôm + nhựa), khác miền vật liệu và thị giác so với thùng/bao bì bìa khô (`cardboard`).
    - `detergent-box` (69), `canister` (142), `bottle-milk*` (472), `bottle-oil*` (315), `bottle-yogurt` (285), `bottle-multicolor*` (244): loại từ bước ánh xạ để tránh nhập nhằng giữa chai nước giặt, chai thực phẩm và can công nghiệp.

---

## 2. Quy trình lọc chống lặp băng chuyền & bảng kết quả

Mọi crop đều lấy trực tiếp từ `Warp-D` (gồm cả `train` 2.452 khung và `test` 522 khung; gán `split=train, split_policy=train_only` cho WasteWise-30) qua các bộ lọc:
1. Kiểm tra EXIF orientation == 1, cạnh ngắn bbox `≥ 96 px` (loại 2.144 crop nhỏ).
2. Loại chồng lấn `≥ 10%` diện tích với bbox thuộc `label15` khác (loại 1.140 crop).
3. Lọc mờ Laplacian variance `≥ 20` trên ảnh xám 256×256 (loại 211 crop).
4. **Khử trùng nội bộ WaRP bằng dHash 64-bit** (Hamming `≤ 8` trong cùng lớp mịn: loại 2 crop).
5. **Giới hạn `≤ 3` crop / `(scene_proxy, fine_class)`** dựa trên tiền tố camera + phút trong tên khung hình (ví dụ `Monitoring_photo1_04-Mar_03-09`: loại 2 crop) và **tối đa 250 ảnh/lớp mịn** (ngẫu nhiên seed 42 trên toàn bộ khung đạt chuẩn để tối đa hóa độ đa dạng: loại 3.620 crop dư).
6. Chuẩn hóa **RGB 256×256** (`ImageOps.fit(..., LANCZOS)`).

### Bảng nhận / loại theo nhãn 15 (`label15`) và lớp mịn (`fine_class`)

| Nhãn 15 (`label15`) | Lớp mịn (`fine_class`) | Bbox thô (Warp-D) | Qua lọc kỹ thuật | Sau pHash & cap 250 | Loại duyệt mắt | **Giữ lại cuối** | Lưới duyệt mắt |
|---|---|---:|---:|---:|---:|---:|---|
| **`plastic_bottles`** | `plastic_water_bottles` | 3.950 | 2.387 | 250 | 1 | **249** | [plastic_water_bottles.jpg](report/dataset-v2-warp/plastic_water_bottles.jpg) |
| **`plastic_bottles`** | `plastic_soda_bottles` | 1.659 | 995 | 250 | 0 | **250** | [plastic_soda_bottles.jpg](report/dataset-v2-warp/plastic_soda_bottles.jpg) |
| **`plastic_detergent_bottles`** | `plastic_detergent_bottles` | 1.004 | 491 | 250 | 0 | **250** | [plastic_detergent_bottles.jpg](report/dataset-v2-warp/plastic_detergent_bottles.jpg) |
| **`glass_bottles`** | `glass_beverage_bottles` | 534 | 383 | 250 | 1 | **249** | [glass_beverage_bottles.jpg](report/dataset-v2-warp/glass_beverage_bottles.jpg) |
| **`metal_cans`** | `aluminum_soda_cans` | 660 | 284 | 250 | 0 | **250** | [aluminum_soda_cans.jpg](report/dataset-v2-warp/aluminum_soda_cans.jpg) |
| `cardboard` *(đã loại)* | `cardboard_packaging` | 812 | 584 | 250 | **250** | **0** | *(đã gỡ lưới — hộp Tetra Pak)* |
| **Tổng cộng** | | **8.619** | **5.124** | **1.500** | **252** | **1.248** | |

**Lý do loại ở bước duyệt mắt (252 ảnh):**
- `tetrapak_composite_beverage_carton_domain_mismatch`: **250** (toàn bộ `juice-cardboard` & `milk-cardboard`).
- `visual_glass_jar_not_bottle`: **1** (tile #19 của `glass_beverage_bottles` là lọ thủy tinh).
- `visual_sauce_or_milk_bottle`: **1** (tile #17 của `plastic_water_bottles` là chai sữa/sốt).

---

## 3. Giới hạn miền & lưu ý khi gộp

- **Đặc thù miền băng chuyền nhà máy:** Toàn bộ ảnh WaRP chụp trên băng chuyền công nghiệp có ánh sáng gắt, vật thể bị bóp méo/dính bẩn nặng và nhãn chữ Nga (Cyrillic). Đây là nguồn bổ sung rất tốt cho độ bền trên rác biến dạng (đặc biệt giúp **`plastic_detergent_bottles`** tăng từ 291 lên ~541, **`glass_bottles`** từ 441 lên ~690 và **`plastic_bottles`** vượt mốc 800), nhưng không đại diện cho bối cảnh bàn/bếp sạch.
- **Lưu ý gộp:** Không lấy thêm từ `Warp-C` hay `Warp-S` vì đó là các ảnh cắt từ cùng `Warp-D`. Chạy `src/build_dataset_v2.py` để khử trùng với 25 ảnh WaRP từng có trong manifest external cũ và với val/test gốc.
