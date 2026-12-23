# Báo cáo thu thập và xử lý ảnh nhãn mịn — Dataset v2 (agy staging)

Ngày hoàn thành: 20/12/2026. Toàn bộ ảnh đã xử lý lưu cục bộ tại `E:/cnntention-data/dataset-v2-staging/agy/` (không đưa vào git); manifest xuất tại `E:/cnntention-data/dataset-v2-staging/agy/manifest.csv` và [decisions/dataset_v2_agy_manifest.csv](../decisions/dataset_v2_agy_manifest.csv).

**Phạm vi & giới hạn:**
- Chỉ thu từ nguồn mở có giấy phép dùng được cho học máy (CC BY 2.0 / CC BY-SA / CC0 / MIT), **không dùng ảnh stock** (Pexels/Pixabay/Unsplash), **không dùng nhánh NC/ND** của LVIS/COCO, tuân thủ `robots.txt` và dừng ngay khi gặp HTTP 429.
- **Chưa lọc trùng với dữ liệu cũ** (`alistairking`, `external`, `external2`, `coarse-external`, val/test) — bước này bàn giao cho Codex xử lý tập trung. **Chưa train, không commit/push.**
- Mọi ảnh đều `split=train`, `split_policy=train_only`, chuẩn hóa **RGB 256×256** (resize giữ tỉ lệ + center crop bằng `ImageOps.fit(..., LANCZOS)`), cạnh ngắn gốc/crop `≥ 96 px`, Laplacian variance `≥ 20`, giới hạn tối đa **3 crop / `(parent_id, fine_class)`**, loại chồng lấn `≥ 10%` với lớp khác khi có bbox.

---

## 1. Tổng quan theo nguồn thu thập

| Nguồn | Giấy phép | Thu / qua lọc kỹ thuật | Loại kỹ thuật (tải/size/blur/overlap) | Loại sau duyệt mắt & cap | **Giữ lại cuối cùng** | Ghi chú kiểm chứng |
|---|---|---:|---:|---:|---:|---|
| **[Open Images v7 — `bbox` train](https://storage.googleapis.com/openimages/web/download_v7.html)** | CC BY 2.0 từng ảnh (giữ `author`, `source_url`, `license`) | 1.969 | 248 *(chung OI)* | 3 | **1.966** | Tải ảnh qua CVDF S3 chính thức (`open-images-dataset.s3.amazonaws.com/train/`) do Flickr trả HTTP 429 khi tải song song. Độ sạch rất cao nhờ có bbox. |
| **[BowerApp (`bower-waste-annotations`)](https://huggingface.co/datasets/BowerApp/bower-waste-annotations)** | MIT | 730 | 194 | 1 *(parent_cap_3)* | **729** | Ảnh điện thoại người dùng thực tế, trích theo nhãn kép `object × material`. Độ sạch cao nhất trong các nguồn. |
| **[LVIS v1.0 (COCO CC-only)](https://www.lvisdataset.org/)** | CC BY / CC BY-SA / PD (chỉ giữ license ID `4, 5, 7, 8`) | 183 | 25 | 0 | **183** | Đã lọc chặt loại toàn bộ ảnh CC BY-NC / ND của COCO. |
| **[Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Coffee_grounds)** | CC0 / CC BY / CC BY-SA từng file | 10 | 0 | 5 | **5** | Dừng sạch theo đúng quy tắc sau khi `upload.wikimedia.org` trả HTTP 429; duyệt mắt từng ảnh giữ 5/10 ảnh `coffee_grounds` thật. |
| **Open Images v7 — `image_level` train** | CC BY 2.0 từng ảnh | 1.974 | *(tính chung trên)* | **1.974** | **0** | **Loại toàn bộ sau duyệt lưới ảnh:** không có bbox nên <30% là vật thể đơn (rất nhiều ảnh hội nghị, quán bar, chân dung, cảnh phòng rộng). |
| **[FloatWaste](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste)** | CC BY 4.0 | 724 | 569 | **724** | **0** | **Loại toàn bộ sau duyệt lưới ảnh:** camera bẫy ảnh ven sông chụp liên tiếp 5–15 khung hình của cùng một mảnh rác trôi + lệch miền nặng (mặt nước đục, rong rêu, mảnh xốp vỡ). |
| **Tổng cộng** | | **5.590** | **1.036** | **2.707** | **2.883** | |

---

## 2. Bảng số ảnh giữ lại theo nhãn 15 (`label15`) và lớp mịn (`fine_class`)

Ánh xạ theo bản cập nhật mới nhất ở [decisions/labels15_vi.csv](../decisions/labels15_vi.csv) (`coffee_grounds → food_waste`, tách `glass_bottles` và `glass_jars`).

### Theo 15 nhãn (`label15`)

| Nhãn 15 (`label15`) | Tên tiếng Việt | Giữ lại (agy) | Đánh giá sau đợt thu |
|---|---|---:|---|
| `clothing_shoes` | Quần áo và giày dép | **898** | Đạt mục tiêu (`clothing` 448 + `shoes` 450). Lưu ý: ảnh `clothing` từ Open Images phần lớn đang mặc trên người. |
| `plastic_bags` | Túi nhựa | **628** | Đạt mục tiêu, độ sạch rất cao (Open Images `Plastic bag` + LVIS `plastic_bag`). |
| `metal_cans` | Lon kim loại | **581** | Đạt mục tiêu, độ sạch rất cao (Open Images `Tin can` 500 + BowerApp `Can/Tin/Cylinder` 80 + LVIS 1). |
| `cardboard` | Bìa các-tông | **457** | Tốt (chủ yếu bao bì bìa in sẵn từ BowerApp 442 + LVIS `carton` 15; ít thùng carton nâu trơn). |
| `glass_bottles` | Chai thủy tinh đồ uống | **84** | Sạch (BowerApp), cần gộp thêm nhánh `greensnap glass` của Codex. |
| `straws_cutlery` | Ống hút và dao muỗng nĩa nhựa | **66** | Rất sạch (Open Images `Drinking straw` 58 + LVIS 8), nhưng chỉ có `plastic_straws`, thiếu `disposable_plastic_cutlery`. |
| `food_containers` | Hộp đựng thức ăn và nắp cốc | **59** | Sạch (BowerApp `Cup/Tub/Bowl/Bucket` & `Box/Card/Tray/Crate` nhựa cứng); thiếu hộp xốp và nắp cốc. |
| `aerosol_cans` | Bình xịt (bình khí) | **36** | Sạch (Open Images `Hair spray`/`Cooking spray` 23 + BowerApp `Aerosol` 13), **vẫn thiếu nhiều**. |
| `plastic_detergent_bottles` | Chai nhựa nước giặt/tẩy | **26** | Sạch (BowerApp `Jug` nhựa cứng), **vẫn thiếu nhiều**. |
| `glass_jars` | Lọ thủy tinh | **25** | Sạch (BowerApp `Jar` thủy tinh), **vẫn thiếu nhiều** (cần bổ sung từ nhánh `greensnap glass` nếu Codex tách được). |
| `plastic_bottles` | Chai nhựa nước ngọt/lọc | **10** | Chỉ còn 10 ảnh LVIS sau khi loại OI image-level (Codex có nhánh `dw_PET`/`dw_HDPEM` sạch hơn). |
| `disposable_cups` | Cốc dùng một lần | **8** | Chỉ còn 8 ảnh LVIS `Dixie_cup` sau khi loại FloatWaste, **thiếu nghiêm trọng**. |
| `food_waste` | Hữu cơ (thức ăn thừa, vỏ trứng, bã cà phê) | **5** | Chỉ còn 5 ảnh `coffee_grounds` sạch từ Commons, **thiếu nghiêm trọng**. |
| `tea_bags` | Túi trà | **0** | **Thiếu nghiêm trọng** (OIDv7 train chỉ có 3 ảnh image-level, LVIS không có ảnh non-NC đủ lớn, Commons bị 429 trước khi tới danh mục này). |
| `paper` | Giấy (báo, tạp chí, giấy văn phòng) | **0** | **Thiếu nghiêm trọng** (OIDv7 `Newspaper`/`Magazine` là image-level không có bbox nên lẫn nhiều cảnh người/phòng và bị loại). |
| **Tổng cộng** | | **2.883** | |

### Theo 15 lớp mịn giữ lại (`fine_class`) và lưới ảnh duyệt mắt

Mỗi lớp đều có lưới mẫu tối đa 40 ảnh ngẫu nhiên (đã tái tạo sau khi áp bộ lọc duyệt mắt) tại `docs/report/dataset-v2/`:

| Lớp mịn (`fine_class`) | Nhãn 15 | Số ảnh giữ | Lưới ảnh duyệt mắt |
|---|---|---:|---|
| `plastic_shopping_bags` | `plastic_bags` | 628 | [plastic_shopping_bags.jpg](report/dataset-v2/plastic_shopping_bags.jpg) |
| `steel_food_cans` | `metal_cans` | 500 | [steel_food_cans.jpg](report/dataset-v2/steel_food_cans.jpg) |
| `cardboard_packaging` | `cardboard` | 457 | [cardboard_packaging.jpg](report/dataset-v2/cardboard_packaging.jpg) |
| `shoes` | `clothing_shoes` | 450 | [shoes.jpg](report/dataset-v2/shoes.jpg) |
| `clothing` | `clothing_shoes` | 448 | [clothing.jpg](report/dataset-v2/clothing.jpg) |
| `glass_beverage_bottles` | `glass_bottles` | 84 | [glass_beverage_bottles.jpg](report/dataset-v2/glass_beverage_bottles.jpg) |
| `aluminum_soda_cans` | `metal_cans` | 81 | [aluminum_soda_cans.jpg](report/dataset-v2/aluminum_soda_cans.jpg) |
| `plastic_straws` | `straws_cutlery` | 66 | [plastic_straws.jpg](report/dataset-v2/plastic_straws.jpg) |
| `plastic_food_containers` | `food_containers` | 59 | [plastic_food_containers.jpg](report/dataset-v2/plastic_food_containers.jpg) |
| `aerosol_cans` | `aerosol_cans` | 36 | [aerosol_cans.jpg](report/dataset-v2/aerosol_cans.jpg) |
| `plastic_detergent_bottles` | `plastic_detergent_bottles` | 26 | [plastic_detergent_bottles.jpg](report/dataset-v2/plastic_detergent_bottles.jpg) |
| `glass_food_jars` | `glass_jars` | 25 | [glass_food_jars.jpg](report/dataset-v2/glass_food_jars.jpg) |
| `plastic_soda_bottles` | `plastic_bottles` | 10 | [plastic_soda_bottles.jpg](report/dataset-v2/plastic_soda_bottles.jpg) |
| `paper_cups` | `disposable_cups` | 8 | [paper_cups.jpg](report/dataset-v2/paper_cups.jpg) |
| `coffee_grounds` | `food_waste` | 5 | [coffee_grounds.jpg](report/dataset-v2/coffee_grounds.jpg) |

---

## 3. Chi tiết lý do loại trong bước duyệt mắt

Tổng cộng **2.707** ứng viên đã bị loại sau bước duyệt lưới ảnh 40 ảnh/lớp (ghi chi tiết từng `id` tại `E:/cnntention-data/dataset-v2-staging/agy/meta/final_exclusions.csv`):
- `oi_image_level_high_scene_noise_visual_audit`: **1.974** — Toàn bộ nhánh nhãn cấp ảnh (không có bbox) của Open Images v7 (`plastic_water_bottles`, `glass_food_jars`, `newspaper`, `magazines`, `cardboard_boxes`, `cardboard_packaging`...) bị lẫn quá nhiều cảnh rộng (hội nghị, quán bar, chân dung, thú cưng) khiến vật thể mục tiêu quá nhỏ hoặc không nằm trong center crop 256×256.
- `floatwaste_river_burst_and_water_domain_shift_visual_audit`: **724** — Toàn bộ FloatWaste bị loại sau khi kiểm tra lưới cho thấy nhiều khung hình burst liên tiếp của cùng 1 vật trôi qua camera cố định ven sông, nền nước đục/rong rêu lệch miền mạnh và các mảnh xốp vỡ không giống hộp/cốc xốp sinh hoạt.
- Loại cá thể duyệt mắt trực tiếp: **8** (`coffee_grounds`: 2 ảnh mùn cưa, 1 ảnh cối xay cà phê, 1 ảnh bánh mùn cưa nén, 1 ảnh biển trưng bày; `clothing`: 1 ảnh tượng, 1 ảnh bề mặt nâu mờ; `plastic_shopping_bags`: 1 ảnh bánh quy trên giấy).
- `parent_cap_3`: **1** — Vượt ngưỡng 3 crop/ảnh cha.

---

## 4. Lưu ý bàn giao cho Codex & khuyến nghị cho các nhãn còn thiếu

1. **Bàn giao cho Codex:** Manifest [decisions/dataset_v2_agy_manifest.csv](../decisions/dataset_v2_agy_manifest.csv) (2.883 hàng) đã đủ cột `id, path, source, source_url, author, license, fine_class, label15, bbox, width, height, parent_id, split, split_policy, sha256, blur_score`. Lưu ý: nhánh `bower_waste_annotations` (729 crop) có thể giao thoa với nhánh `bower_` trong `coarse_external_manifest.csv` — duplicate guard của Codex sẽ tự khử trùng sạch phần này.
2. **Các nhãn vẫn thiếu nghiêm trọng sau đợt thu nguồn mở sạch:**
   - `tea_bags` (0), `paper` (0), `food_waste` (5), `disposable_cups` (8), `glass_jars` (25), `plastic_detergent_bottles` (26), `aerosol_cans` (36), `food_containers` (59), `straws_cutlery` (66).
   - Thực nghiệm thu thập cho thấy **nhãn cấp ảnh không có bbox trên kho ảnh web lớn không đủ sạch** để đưa thẳng vào phân loại đơn vật, còn các bộ rác ngoài trời theo chuỗi camera (như FloatWaste) có độ trùng lặp khung hình và lệch miền cao.
   - **Hướng bổ sung thực tế nhất:** (a) chạy lại Wikimedia Commons sau hết backoff riêng cho `Tea_bags`, `Egg_shells`, `Spray_cans`, `Paper_cups`, `Plastic_cutlery` ở tốc độ chậm; (b) với `tea_bags`, `coffee_grounds`, `aerosol_cans`, `plastic_detergent_bottles`, `disposable_cups`, cân nhắc **tự chụp 100–200 ảnh smartphone đời thực/lớp** (nhiều góc/nền gia đình) để lấp dứt điểm các lớp lõi 15 nhãn.
