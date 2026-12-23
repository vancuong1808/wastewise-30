# Báo cáo thu thập bổ sung Đợt 3 (agy-r3) cho các nhãn thiếu — Dataset v2

Ngày hoàn thành: 20/12/2026. Toàn bộ ảnh đã xử lý lưu cục bộ tại `E:/cnntention-data/dataset-v2-staging/agy-r3/`; manifest xuất tại `E:/cnntention-data/dataset-v2-staging/agy-r3/manifest.csv` và [decisions/dataset_v2_agy_r3_manifest.csv](../decisions/dataset_v2_agy_r3_manifest.csv) (cùng schema với manifest agy trước).

**Phạm vi & quy tắc:**
- Chỉ dùng nguồn có giấy phép mở dùng được cho học máy (**CC BY 2.0 / CC BY-SA / CC0 / PD**), **không dùng ảnh stock** (Pexels/Pixabay/Unsplash/Google Images), **không dùng nhánh NC/ND**, tuân thủ `robots.txt` và dừng sạch khi gặp HTTP 429.
- Chuẩn xử lý giữ nguyên pipeline: crop bbox khi có, cạnh ngắn `≥ 96 px`, Laplacian variance `≥ 20`, resize **256×256 RGB** giữ tỉ lệ + center crop, giới hạn tối đa **3 crop / `(parent_id, fine_class)`**.
- **Chưa lọc trùng so với kho cũ** (sẽ chạy guard của `src/build_dataset_v2.py` khi gộp). **Không train, không commit/push.**

---

## 1. Tổng hợp nguồn Đợt 3 (đã dùng & bị chặn/bỏ qua)

| Nguồn | Giấy phép & phiên bản | Thu qua lọc kỹ thuật | Loại sau duyệt mắt | **Giữ lại cuối cùng** | Ghi chú |
|---|---|---:|---:|---:|---|
| **[Open Images v7 — `bbox` train](https://storage.googleapis.com/openimages/web/download_v7.html)** (tải qua CVDF S3) | CC BY 2.0 từng ảnh (`author`, `source_url`, `license` từ CSV gốc) | 664 | 416 | **248** | Loại sẵn 3.674 `ImageID` đã thu ở Đợt 2. Nhánh `Perfume` (`/m/0p833`, 204 ảnh giữ) và `Plastic bag` / `Drinking straw` rất sạch. **Loại toàn bộ 415 ảnh `Jug`/`Soap dispenser`** vì duyệt mắt cho thấy chủ yếu là bình/ấm gốm sứ. |
| **[LVIS v1.0 (COCO CC-only)](https://www.lvisdataset.org/)** (`lvis_v1_train.json`) | CC BY / CC BY-SA / PD (chỉ giữ license ID `4, 5, 7, 8`) | 84 | 3 | **81** | Thu bổ sung `wine_bottle`, `beer_bottle`, `jar`, `water_bottle`, `shopping_bag`; độ sạch rất cao. |
| **[Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Tea_bags)** | CC0 / CC BY / CC BY-SA từng file | 87 | 19 | **68** | Giãn cách ≥2,5s/req và tải ảnh preview nhẹ; thu được **80 `tea_bags`** + **7 `aerosol_cans`** trước khi `upload.wikimedia.org` trả HTTP 429 và script dừng sạch. |
| **WaRP** ([Kaggle](https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset), v3) | CC0: Public Domain | — | — | **0** *(chưa tải)* | Cần đăng nhập/API Kaggle của người dùng (không đăng nhập thay, không lách); không có bản gương sạch trên HF. |
| **ZeroWaste** ([ai.bu.edu/zerowaste](https://ai.bu.edu/zerowaste/)) | CC BY-NC 4.0 | — | — | **0** *(bỏ qua)* | Giấy phép phi thương mại (NC), không thuộc danh sách giấy phép đợt này. |
| **HF search (`warp`, `tea bag`, `aerosol`, `detergent`, `paper cup`...)** | Hỗn hợp | — | — | **0** *(bỏ qua)* | Các repo khớp từ khóa trên HF chủ yếu là dữ liệu robot thao tác (`lerobot`/`so101`/`RoboCOIN` video) hoặc không có bbox/nhãn phân loại ảnh độc lập. |
| **Tổng cộng Đợt 3** | | **835** | **438** | **397** | |

---

## 2. Bảng số ảnh theo nhãn 15 (`label15`) — trước & sau Đợt 3

> **Lưu ý:** Cột *Dự kiến sau gộp* là phép cộng thô trước bước `build_dataset_v2.py` duplicate guard; số thực nhận cuối cùng có thể giảm nhẹ nếu có ảnh trùng kho cũ.

| Nhãn 15 (`label15`) | Train v2 hiện có (Codex) | **Thêm ở Đợt 3 (agy-r3)** | Dự kiến trước dedup | Mục tiêu (≥800) | Nhận xét |
|---|---:|---:|---:|---:|---|
| **`glass_jars`** | 496 | **+236** | ~732 | Còn thiếu ~68 | **Tăng mạnh nhất** (+204 lọ nước hoa/mỹ phẩm thủy tinh OI `Perfume` + 32 lọ LVIS `jar`). |
| **`tea_bags`** | 236 | **+66** | ~302 | Còn thiếu ~498 | Toàn bộ từ Wikimedia Commons `Category:Tea_bags` (đã loại 14 ảnh nhiễu ở lưới 40 ảnh đầu; 26 ảnh còn lại ngoài lưới nên duyệt mắt thêm khi gộp). |
| **`plastic_bags`** | 508 | **+41** | ~549 | Còn thiếu ~251 | Rất sạch (OI `Plastic bag` + LVIS `shopping_bag`). |
| **`glass_bottles`** | 441 | **+37** | ~478 | Còn thiếu ~322 | Rất sạch (LVIS `wine_bottle` + `beer_bottle`). |
| **`straws_cutlery`** | 466 | **+7** | ~473 | Còn thiếu ~327 | Rất sạch (OI `Drinking straw` mở rộng). |
| **`plastic_bottles`** | 515 | **+7** | ~522 | Còn thiếu ~278 | Rất sạch (LVIS `water_bottle`). |
| **`aerosol_cans`** | 291 | **+3** | ~294 | Còn thiếu ~506 | Chỉ giữ 3/8 sau khi loại sơ đồ kỹ thuật và ảnh nhà máy từ Commons. |
| **`plastic_detergent_bottles`** | 291 | **0** | 291 | Còn thiếu ~509 | Đã loại toàn bộ 415 ảnh OI `Jug`/`Soap dispenser` do lệch sang bình/ấm gốm sứ. |
| **`disposable_cups`** | 519 | **0** | 519 | Còn thiếu ~281 | Commons bị 429 trước khi tới danh mục `Paper_cups`. |
| **Tổng Đợt 3** | | **+397** | | | |

### Theo lớp mịn (`fine_class`) và lưới duyệt mắt Đợt 3

| Lớp mịn (`fine_class`) | Nhãn 15 | Giữ lại | Lưới ảnh duyệt mắt (sau lọc) |
|---|---|---:|---|
| `glass_cosmetic_containers` | `glass_jars` | 204 | [glass_cosmetic_containers.jpg](report/dataset-v2-r3/glass_cosmetic_containers.jpg) |
| `tea_bags` | `tea_bags` | 66 | [tea_bags.jpg](report/dataset-v2-r3/tea_bags.jpg) |
| `plastic_shopping_bags` | `plastic_bags` | 41 | [plastic_shopping_bags.jpg](report/dataset-v2-r3/plastic_shopping_bags.jpg) |
| `glass_beverage_bottles` | `glass_bottles` | 37 | [glass_beverage_bottles.jpg](report/dataset-v2-r3/glass_beverage_bottles.jpg) |
| `glass_food_jars` | `glass_jars` | 32 | [glass_food_jars.jpg](report/dataset-v2-r3/glass_food_jars.jpg) |
| `plastic_straws` | `straws_cutlery` | 7 | [plastic_straws.jpg](report/dataset-v2-r3/plastic_straws.jpg) |
| `plastic_water_bottles` | `plastic_bottles` | 7 | [plastic_water_bottles.jpg](report/dataset-v2-r3/plastic_water_bottles.jpg) |
| `aerosol_cans` | `aerosol_cans` | 3 | [aerosol_cans.jpg](report/dataset-v2-r3/aerosol_cans.jpg) |

---

## 3. Lý do loại trong bước duyệt mắt (438 ảnh)

Ghi đầy đủ từng `id` tại `E:/cnntention-data/dataset-v2-staging/agy-r3/meta/final_exclusions.csv`:
- `oi_jug_soap_dispenser_ceramic_pitchers_visual_audit`: **415** — Toàn bộ nhánh `Jug` + `Soap dispenser` của Open Images v7 bị loại vì ảnh thực tế chủ yếu là bình/ấm gốm sứ, thủy tinh, không phải chai nước giặt nhựa.
- `tea_bags` (loại cá thể trên lưới 40 ảnh đầu): **14** — chim bồ câu (1), bát trà matcha (1), tường trưng bày (1), cốc trà không thấy túi trà (2), kệ hộp siêu thị (1), chai sữa (1), bánh ngọt/bàn ăn (1), ấm siêu tốc (1), tượng đen trắng (1), bát súp (1), quầy buffet (1), gia vị bàn ăn (1), cận cảnh chữ nhãn (1).
- `aerosol_cans` (loại cá thể): **5** — sơ đồ mặt cắt bình xịt (3), ảnh nhà máy đen trắng (1), thùng carton chứa nhiều lon (1).
- `plastic_shopping_bags` (loại cá thể): **2** — túi giấy có quai.
- `glass_cosmetic_containers` (loại cá thể): **1** — chai rượu Cognac.
- `plastic_water_bottles` (loại cá thể): **1** — ảnh gần trùng tile 00.

---

## 4. Khuyến nghị bước tiếp theo để lấp đủ ≥800 ảnh/nhãn

1. **Tải thủ công WaRP (CC0 trên Kaggle) bằng tài khoản người dùng:** Nhánh `WaRP-C` (10.406 crop thực tế) có sẵn các lớp `detergent-*`, `bottle-*`, `glass-*` — chỉ riêng bộ này sẽ giải quyết đồng thời 3 nhãn còn thiếu lớn là **`plastic_detergent_bottles`**, **`plastic_bottles`** và **`glass_bottles`**.
2. **Với `tea_bags`, `aerosol_cans`, `disposable_cups`:** Nguồn mở có bbox + giấy phép thương mại/CC sạch gần như đã cạn sau 3 đợt quét (Open Images v7 boxable + LVIS CC-only + BowerApp + Commons). Phương án hiệu quả và sạch nhất là **tự chụp 100–200 ảnh smartphone đời thực/nhãn** (hoặc chờ hết cửa sổ backoff Commons để quét nốt `Category:Paper_cups` và `Category:Plastic_cutlery`).
