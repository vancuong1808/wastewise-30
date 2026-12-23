# Khảo sát nguồn ảnh có nhãn lớp mịn (khớp 30 lớp) cho các lớp yếu

Ngày kiểm chứng: 20/12/2026. Khảo sát chỉ đọc metadata công khai (CSV mô tả lớp, JSON/README chính thức, trang danh mục được phép theo `robots.txt` và điều khoản dịch vụ gốc); **không tải dataset lớn**, không đăng nhập thay người dùng, không sửa manifest/split và không commit/push.

Tài liệu này tiếp nối và **không lặp lại** các bộ đã khảo sát/đã dùng trong [waste-dataset-options.md](waste-dataset-options.md), [waste-dataset-options-v2.md](waste-dataset-options-v2.md), [coarse-label-datasets.md](coarse-label-datasets.md), [external-data-round2.md](../external-data-round2.md) và [coarse-external-report.md](../coarse-external-report.md) (TrashNet, TACO, RealWaste, WaRP, TrashIVL, GD/D.Waste, ZeroWaste, Mostafa/garbage12, TrashBox, Clothing CC0, GreenSnap v2, SWiM3). Với Open Images và Wikimedia Commons, chỉ nêu **các lớp mịn / nhánh image-level và danh mục cụ thể chưa khai thác** ở Round 1–2.

---

## 1. Tóm tắt phát hiện chính & ranh giới pháp lý

1. **Kho lớn khả thi nhất về cả số lượng lẫn quyền từng ảnh là [Open Images v7](https://storage.googleapis.com/openimages/web/download_v7.html) (tập train ~1,74M ảnh, CC BY 2.0 có tác giả & URL Flickr từng ảnh)** — đặc biệt là **nhánh nhãn cấp ảnh (20.932 lớp trong `oidv7-class-descriptions.csv`)** chưa được khai thác ở Round 1–2. Nhánh này có khớp 1-1 cho nhiều lớp rất hiếm như `Tea bag` (`/m/01fgyj`), `Eggshell` (`/m/0f52bd`), `Laundry detergent` (`/m/07x6ml`), `Bin bag` (`/m/05lw7z`), `Polystyrene` (`/m/016jr1`), `Leftovers` (`/m/02p74bx`), `Cardboard box` (`/m/075nhf`), `Cardboard packaging` (`/m/033rv2`), `Aluminum can` (`/m/0gjbv4m`), kết hợp nhánh boxable (`Drinking straw`, `Plastic bag`, `Hair spray`, `Cooking spray`, `Tin can`, `Footwear`).
2. **[LVIS v1.0](https://www.lvisdataset.org/) (1.203 lớp trên ảnh COCO 2017, kèm metadata giấy phép Flickr CC từng ảnh)** bổ sung trực tiếp các lớp có bbox/mask mịn: `aerosol_can`, `tea_bag`, `detergent`, `dishwasher_detergent`, `straw_(for_drinking)`, `Dixie_cup` (`paper_cup`), `plastic_bag`, `shopping_bag`, `pop_(soda)`, `shoe`, `boot`, `shirt`/`trousers`/`dress`/`jacket`.
3. **Các bộ chuyên biệt rác/đối tượng mới đáng chú ý:** [FloatWaste](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste) (CC BY 4.0, 25 lớp mịn, rất mạnh cho `D_polystyrene`, `DH_lid`, `M_aerosol`, `S_straw`, `H_utensil`, `M_foodcan/tin` nhưng nền mặt nước sông), [pLitterStreet](https://zenodo.org/records/8288500) (CC BY 4.0, ảnh đường phố VN/Thái Lan/Sri Lanka, khớp `Plastic Bag`, `Straw`, `Bottle`), [BowerApp](https://huggingface.co/datasets/BowerApp/bower-waste-annotations) (MIT, có nhãn kép `object × material` gồm `Aerosol`), [Fashionpedia](https://fashionpedia.github.io/) (CC BY 4.0, rất lớn cho `shoes` và `clothing`), [Corrugated Cardboard Boxes](https://github.com/chanllon/corrugated-cardboard-boxes-dataset) (thùng carton đời thực), [CLICK Trash](https://data.mendeley.com/) (13 lớp ngoài trời, 1.126 ảnh).
4. **Cảnh báo bắt buộc về ảnh stock (Pexels / Pixabay / Unsplash): KHÔNG ĐƯỢC DÙNG.** Điều khoản dịch vụ hiện hành của cả ba nền tảng đều **cấm rõ ràng** việc thu thập tự động (scraping/bulk harvesting) và sử dụng ảnh để xây dựng tập dữ liệu huấn luyện mô hình AI/ML nếu không có thỏa thuận thương mại riêng. Không đề xuất khai thác 3 nguồn này.
5. **Tác động của phương án gộp 15 lớp ([class_groups15.csv](../../decisions/class_groups15.csv)):** Gộp `steel_food_cans + aluminum_food_cans + aluminum_soda_cans → metal_cans`, `eggshells + food_waste → food_waste`, `plastic_shopping_bags + plastic_trash_bags → plastic_bags`, `plastic_food_containers + styrofoam_food_containers + plastic_cup_lids → food_containers`, `paper_cups + styrofoam_cups → disposable_cups` giúp giải quyết phần lớn bài toán bất khả thi khi phân biệt bằng mắt thường (như lon thép vs lon nhôm). Tuy nhiên **4 lớp đứng độc lập ở cả 30 lẫn 15 lớp** (`coffee_grounds`, `tea_bags`, `aerosol_cans`, `plastic_detergent_bottles`) vẫn cần tập trung cao độ nhất.

---

## 2. Bảng tổng hợp theo 23 lớp mịn ưu tiên

> **Lưu ý số liệu:** `Ước tính thô` là số ảnh/bbox có nhãn nguồn trước lọc; `Ước tính giữ lại (sau lọc & duyệt mắt)` là ước lượng thận trọng dựa trên kinh nghiệm Round 2 (Commons giữ ~14–25%; Open Images nhãn hẹp giữ ~20–40%; detection crop nhỏ/nền nước giữ ~25–50%). Các lớp có số train hiện có trong brief được ghi kèm.

| Lớp 30 (`class`) | Nhóm 15 (`label15`) | Nguồn mịn khả thi nhất (mới / chưa khai thác hết) | Ước tính thô / Giữ lại thực tế | Công sức duyệt | Tình trạng nguồn (mục tiêu +300–800) |
|---|---|---|---|---|---|
| **`coffee_grounds`** *(215)* | `coffee_grounds` | Wikimedia `Category:Coffee_grounds` (74 file trực tiếp) | ~70–100 / **~20–40** | Vừa | **Thiếu nghiêm trọng** *(không có trong OIDv7, LVIS, FloatWaste)* |
| **`tea_bags`** *(231)* | `tea_bags` | OIDv7 image-level `Tea bag` (`/m/01fgyj`); LVIS `tea_bag`; Wikimedia `Category:Tea_bags` (211 file + 16 subcat) | ~300–800 / **~100–250** | Cao *(nhiều ảnh hộp trà/tách trà)* | **Thiếu** *(cần kiểm đếm OIDv7 train)* |
| **`aerosol_cans`** *(253)* | `aerosol_cans` | OIDv7 boxable `Hair spray` (`/m/05w9t9`) + `Cooking spray` (`/m/07mcwg`); LVIS `aerosol_can`; FloatWaste `M_aerosol` (171 box); BowerApp `Aerosol`; Wikimedia `Category:Spray_cans` (108 file + 12 subcat) | ~600–1.500 / **~250–500** | Vừa | **Vừa** *(có thể tiệm cận mục tiêu nếu ghép 4 nguồn)* |
| **`plastic_detergent_bottles`** *(288)* | `plastic_detergent_bottles` | OIDv7 image-level `Laundry detergent` (`/m/07x6ml`) + `Bleach` (`/m/030l0j`); LVIS `detergent` + `dishwasher_detergent`; FloatWaste `H_otherbottle` (270 box) | ~400–1.000 / **~150–350** | Cao *(lẫn túi bột giặt/chai sản phẩm sạch)* | **Thiếu–Vừa** |
| **`plastic_straws`** | `straws_cutlery` | OIDv7 boxable `Drinking straw` (`/m/03v5tg`); LVIS `straw_(for_drinking)`; pLitterStreet `Straw`; FloatWaste `S_straw` (174 box); Wikimedia `Category:Drinking_straws` (53 + 13 subcat) | ~1.500–3.000 / **~400–800** | Vừa *(crop nhỏ, dễ mờ)* | **Đủ** |
| **`disposable_plastic_cutlery`** | `straws_cutlery` | FloatWaste `H_utensil` (197 box); Wikimedia `Category:Plastic_cutlery` (53 + 5 subcat); OIDv7/LVIS `Fork`/`Spoon`/`Knife` (tỷ lệ nhựa rất thấp) | ~300–500 sạch / **~80–200** | Rất cao *(lẫn dao thìa inox)* | **Thiếu nghiêm trọng** *(nên gộp chung `straws_cutlery` ở 15 lớp)* |
| **`plastic_shopping_bags`** | `plastic_bags` | OIDv7 boxable `Plastic bag` (`/m/05gqfk`) + image-level `Shopping bag` (`/m/02p4mnq`); LVIS `plastic_bag` + `shopping_bag`; pLitterStreet `Plastic Bag`; CLICK Trash `Plastic Bag`; Wikimedia `Category:Plastic_bags` (338 + 25 subcat) | >5.000 / **~800+** | Vừa *(lọc túi vải/giấy ở `shopping_bag`)* | **Đủ dồi dào** |
| **`plastic_trash_bags`** | `plastic_bags` | OIDv7 image-level `Bin bag` (`/m/05lw7z`); Wikimedia `Category:Garbage_bags` (subcats); lọc túi rác đen từ OIDv7 `Plastic bag` | ~300–800 / **~100–300** | Cao | **Thiếu–Vừa** *(ổn nếu gộp `plastic_bags`)* |
| **`paper_cups`** | `disposable_cups` | LVIS `Dixie_cup` (`paper_cup`); OIDv7 `Coffee cup` (`/m/02p5f1q`, lọc mạnh cốc sứ); FloatWaste `PH_cup` (1.087 box, lọc nhựa vs giấy); CLICK Trash `Paper Cup`; Wikimedia `Category:Paper_cups` (233 + 10 subcat) | ~1.500–3.000 / **~350–700** | Cao *(dễ lẫn cốc sứ/cốc nhựa)* | **Đủ–Vừa** |
| **`styrofoam_cups`** | `disposable_cups` | OIDv7 `Polystyrene` (`/m/016jr1`, lọc cốc); FloatWaste `D_polystyrene` (3.652 box, lọc cốc) | ~100–300 / **~30–100** | Rất cao *(lẫn mút xốp đóng gói)* | **Thiếu nghiêm trọng** |
| **`eggshells`** | `food_waste` | OIDv7 image-level `Eggshell` (`/m/0f52bd`); Wikimedia `Category:Egg_shells` (69 + 4 subcat) | ~200–600 / **~80–200** | Vừa *(lọc trứng nguyên vỏ)* | **Thiếu** *(ổn hơn khi gộp `food_waste`)* |
| **`food_waste`** | `food_waste` | OIDv7 image-level `Leftovers` (`/m/02p74bx`) + `Compost` (`/m/01ss0`); Voxel51 `food-waste-dataset` (375 ảnh, MIT); `zichengzichengzi/Food-Waste-Dataset` (căng-tin); Wikimedia `Category:Food_waste` (157 + 23 subcat) | ~1.000–2.500 / **~350–700** | Cao *(tránh ảnh món ăn đẹp chưa ăn)* | **Đủ–Vừa** |
| **`plastic_food_containers`** | `food_containers` | OIDv7 `Take-out food` (`/m/01w53b`) + `Lunchbox` (`/m/02lfqj`); FloatWaste `P_foodcontainer` (730 box, cần kiểm tra nhựa vs giấy); *(chờ mở khóa: FDPWaste `Plastic Box`)* | ~500–1.200 / **~150–350** | Cao *(nhiều ảnh thức ăn bên trong che hộp)* | **Thiếu–Vừa** |
| **`styrofoam_food_containers`** | `food_containers` | FloatWaste `D_polystyrene` (3.652 box, lọc hộp cơm xốp); OIDv7 `Polystyrene` (`/m/016jr1`) + `Take-out food` | ~400–1.000 / **~100–250** | Rất cao *(mút vỡ/nền nước)* | **Thiếu nghiêm trọng** |
| **`plastic_cup_lids`** | `food_containers` | FloatWaste `DH_lid` (779 box); LVIS `bottle_cap` (chủ yếu nắp chai, rất ít nắp cốc); *(chờ mở khóa: FDPWaste `Cup Lid`)* | ~300–779 / **~80–200** | Cao *(lẫn nắp chai/nắp hộp)* | **Thiếu nghiêm trọng** |
| **`cardboard_boxes`** | `cardboard` | OIDv7 image-level `Cardboard box` (`/m/075nhf`) + boxable `Box` (`/m/025dyy`); `chanllon/corrugated-cardboard-boxes-dataset`; FloatWaste `P_cardboard` (1.160 box); Wikimedia `Category:Cardboard_boxes` (236 + 14 subcat) | >3.000 / **~800+** | Vừa | **Đủ dồi dào** |
| **`cardboard_packaging`** | `cardboard` | OIDv7 image-level `Cardboard packaging` (`/m/033rv2`); LVIS `carton`; BowerApp `Box/Card/Tray/Crate` + `Gable Top` (material=paper/cardboard) | ~800–1.500 / **~300–600** | Cao *(ranh giới `boxes` vs `packaging`)* | **Đủ–Vừa** |
| **`office_paper`** | `paper` | CLICK Trash `Crumbled Paper`; lọc chọn lọc từ OIDv7 `Paper` / Wikimedia subcats *(Round 2 cho thấy Commons rất nhiều bản scan/tờ rơi)* | ~200–400 / **~50–150** | Rất cao *(lọc scan/in ấn/tạp chí)* | **Thiếu nghiêm trọng** |
| **`clothing`** | `clothing_shoes` | Fashionpedia (CC BY 4.0, hàng chục nghìn ảnh); OIDv7 boxable `Clothing`/`Shirt`/`Trousers`/`Dress`/`Jacket`; LVIS `shirt`/`trousers`/`dress`/`jacket` | >20.000 / **~800+** | Thấp–Vừa *(chú ý lệch miền sang đồ mặc trên người)* | **Đủ dồi dào** *(nhưng thiếu ảnh rác dệt may bẩn)* |
| **`shoes`** | `clothing_shoes` | Fashionpedia `shoe` (CC BY 4.0); OIDv7 boxable `Footwear`/`Boot`/`Sandal` + image-level `Shoe`/`Sneakers`; LVIS `shoe`/`boot`; Wikimedia `Category:Shoes` (523 file) | >15.000 / **~800+** | Thấp–Vừa *(chọn ảnh giày đặt rời/cũ thay vì ảnh studio)* | **Đủ dồi dào** |
| **`steel_food_cans`** | `metal_cans` | OIDv7 boxable `Tin can` (`/m/02jnhm`); FloatWaste `M_foodcan/tin` (388 box); Wikimedia `Category:Cans` (105 file) | ~1.500+ chung `food_can` / **rất ít xác minh được thép 100%** | Rất cao *(mắt thường không chắc thép vs nhôm)* | **Đủ cho `metal_cans` (15 lớp); Thiếu nếu tách thép/nhôm (30 lớp)** |
| **`aluminum_food_cans`** | `metal_cans` | OIDv7 `Aluminum can` (`/m/0gjbv4m` — phần lớn là lon nước ngọt) + `Tin can`; FloatWaste `M_foodcan/tin` | Tương tự trên | Rất cao | **Đủ cho `metal_cans` (15 lớp); Thiếu nếu tách thép/nhôm (30 lớp)** |
| **`plastic_soda_bottles`** | `plastic_bottles` | LVIS `pop_(soda)` (lọc chai nhựa); pLitterStreet `Bottle`; Wikimedia `Category:PET_bottles` (167 + 9 subcat); BowerApp (`Bottle` + `Plastic`) | ~1.500–3.000 / **~350–700** | Cao *(phân biệt chai soda vs chai nước lọc)* | **Đủ–Vừa** *(dồi dào hơn nhiều nếu gộp `plastic_bottles`)* |

---

## 3. Danh sách nguồn xếp hạng & đánh giá chi tiết

### Hạng 1 — [Open Images v7 (nhánh Train Boxable + Image-Level 20.932 lớp)](https://storage.googleapis.com/openimages/web/download_v7.html)
- **Lớp mịn khớp:** 18/23 lớp ưu tiên — đặc biệt các MID image-level chưa khai thác: `Tea bag` (`/m/01fgyj`), `Eggshell` (`/m/0f52bd`), `Laundry detergent` (`/m/07x6ml`), `Bleach` (`/m/030l0j`), `Bin bag` (`/m/05lw7z`), `Shopping bag` (`/m/02p4mnq`), `Polystyrene` (`/m/016jr1`), `Leftovers` (`/m/02p74bx`), `Compost` (`/m/01ss0`), `Take-out food` (`/m/01w53b`), `Cardboard box` (`/m/075nhf`), `Cardboard packaging` (`/m/033rv2`), `Aluminum can` (`/m/0gjbv4m`), và các MID boxable: `Drinking straw` (`/m/03v5tg`), `Plastic bag` (`/m/05gqfk`), `Hair spray` (`/m/05w9t9`), `Cooking spray` (`/m/07mcwg`), `Tin can` (`/m/02jnhm`), `Footwear`/`Boot`/`Sandal`, `Clothing`.
- **Loại ảnh:** 100% ảnh chụp đời thực Flickr (nền lộn xộn đa dạng).
- **Giấy phép:** **CC BY 2.0 từng ảnh**, cung cấp đầy đủ `OriginalURL`, `Author`, `License` trong file CSV metadata chính thức — khớp hoàn toàn chuẩn provenance của `external-data-round2.md`.
- **Nghi vấn nhiễu / trùng core:** Nguy cơ trùng thấp với core `alistairking` nhưng vẫn phải chạy duplicate guard (vì Round 1 đã nhận 187 ảnh Open Images từ val/test — nên chỉ lấy từ split `train` và lọc loại ID đã dùng). Nhánh image-level không có bbox nên cần crop trung tâm hoặc lọc ảnh mà vật là chủ thể chính.
- **Cách tải:** Không cần đăng nhập; tải file CSV metadata nhỏ (`oidv7-train-annotations-human-imagelabels.csv` / `oidv6-train-annotations-bbox.csv`) lọc đúng MID rồi tải riêng từng ảnh đã chọn (hoặc dùng FiftyOne theo danh sách class).
- **Công sức duyệt:** Trung bình (boxable) đến Cao (image-level).

### Hạng 2 — [LVIS v1.0 (Large Vocabulary Instance Segmentation)](https://www.lvisdataset.org/)
- **Lớp mịn khớp:** `aerosol_can`, `tea_bag`, `detergent`, `dishwasher_detergent`, `straw_(for_drinking)`, `Dixie_cup` (`paper_cup`), `plastic_bag`, `shopping_bag`, `pop_(soda)`, `box`, `carton`, `shoe`, `boot`, `shirt`/`trousers`/`dress`/`jacket`/`sweater`.
- **Số ảnh ước tính:** Dựa trên ~100k ảnh train COCO 2017; các lớp phổ biến (`shoe`, `plastic_bag`, `clothing`, `box`) có hàng nghìn instance; các lớp đuôi dài (`aerosol_can`, `tea_bag`, `detergent`, `Dixie_cup`, `straw_(for_drinking)`) thường có từ vài chục đến vài trăm instance (cần đọc file JSON annotation ~30 MB để đếm chính xác).
- **Loại ảnh:** Ảnh chụp đời thực nền lộn xộn (COCO/Flickr), có sẵn **bbox + polygon mask** giúp crop sát đối tượng.
- **Giấy phép:** Annotation **CC BY 4.0**; ảnh COCO lưu sẵn `license` ID Flickr từng ảnh (chỉ lọc giữ ảnh CC0 / CC BY / CC BY-SA, loại ảnh CC BY-NC nếu dự án yêu cầu).
- **Nghi vấn nhiễu / trùng core:** Rất ít trùng với `alistairking`; lưu ý đồng nghĩa `plastic_bag` trong LVIS có cả `paper_bag` nên bắt buộc duyệt mắt; nhiều object nhỏ nằm xa trong cảnh rộng (cần áp ngưỡng cạnh ngắn ≥96 px như C1).
- **Cách tải:** Không cần đăng nhập (tải JSON từ `lvisdataset.org` + tải chọn lọc URL Flickr/COCO của ảnh khớp).
- **Công sức duyệt:** Thấp–Vừa (vì có bbox/mask sẵn).

### Hạng 3 — [FloatWaste (HF / Zenodo `10.5281/zenodo.21934286`)](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste)
- **Lớp mịn khớp:** 25 lớp rác mịn, đặc biệt giá trị cho các lớp dự án đang rất thiếu: `D_polystyrene` (**3.652 bbox**), `P_cardboard` (**1.160**), `PH_cup` (**1.087**), `DH_lid` (**779**), `P_foodcontainer` (**730**), `M_foodcan/tin` (**388**), `H_otherbottle` (**270**), `H_utensil` (**197**), `S_straw` (**174**), `M_aerosol` (**171**).
- **Loại ảnh:** 7.906 ảnh thực tế từ camera giám sát sông tại Úc (Hobart, NSW) và Indonesia (Citarum). **Lệch miền cần lưu ý:** nền là mặt nước sông/rác trôi nổi, nhiều vật bị ướt, bẩn, chìm một phần hoặc kích thước nhỏ.
- **Giấy phép:** **CC BY 4.0** chung cho toàn bộ dataset (tác giả tự thu thập).
- **Nghi vấn nhiễu / trùng core:** Độc lập 100% với core `alistairking`; `PH_cup` gồm cả cốc giấy và cốc nhựa cứng, `D_polystyrene` gồm cả hộp xốp, cốc xốp và mảnh xốp vỡ → cần duyệt mắt khi tách sang lớp mịn.
- **Cách tải:** Không cần đăng nhập (HF/Zenodo; file JSON COCO nhỏ có thể đọc trước để lập danh sách ảnh cần tải thay vì tải cả 38,1 GB).
- **Công sức duyệt:** Cao (lọc mờ, lọc kích thước, tách `styrofoam_cups` vs `styrofoam_food_containers`).

### Hạng 4 — [Wikimedia Commons (các danh mục mịn theo lớp)](https://commons.wikimedia.org/wiki/Main_Page)
- **Lớp mịn khớp & số file trực tiếp đã kiểm chứng (chưa tính đệ quy subcat):** `Coffee_grounds` (74), `Tea_bags` (211 + 16 subcat), `Spray_cans` (108 + 12 subcat), `Drinking_straws` (53 + 13 subcat), `Plastic_cutlery` (53 + 5 subcat), `Plastic_bags` (338 + 25 subcat), `Paper_cups` (233 + 10 subcat), `Egg_shells` (69 + 4 subcat), `Food_waste` (157 + 23 subcat), `Cardboard_boxes` (236 + 14 subcat), `PET_bottles` (167 + 9 subcat), `Cans` (105), `Shoes` (523).
- **Loại ảnh:** Hỗn hợp ảnh chụp đời thực, ảnh tư liệu và một số ảnh studio/minh họa (phải duyệt từng ảnh như Round 2).
- **Giấy phép:** **CC0 / CC BY / CC BY-SA từng file**, đầy đủ tác giả và URL trang mô tả.
- **Nghi vấn nhiễu / trùng core:** Không trùng `alistairking`; tuy nhiên tỷ lệ loại do lệch chủ thể/nền sạch ở Round 2 khá cao (~85%), nên quy mô thực nhận mỗi lớp thường chỉ đạt **20–100 ảnh**.
- **Cách tải:** Không cần đăng nhập; tuân thủ `robots.txt` (không gọi `/w/` bị chặn, dùng trang `/wiki/Category:...` với tốc độ chậm ≥3s/request và xử lý HTTP 429 đúng quy trình `src/collect_external2.py`).
- **Công sức duyệt:** Cao, nhưng là **nguồn mở duy nhất có ảnh thật đáng tin cậy** cho `coffee_grounds` và `eggshells`.

### Hạng 5 — [BowerApp (`BowerApp/bower-waste-annotations`, HF)](https://huggingface.co/datasets/BowerApp/bower-waste-annotations) & [pLitterStreet (Zenodo `8288500`)](https://zenodo.org/records/8288500)
- **BowerApp (MIT, 1.440 ảnh / 2.546 bbox):** Ảnh điện thoại người dùng thực tế (hợp tác Google.org). C1 trước đây chỉ lấy nhãn thô (`material`), nhưng bản gốc HF có **nhãn kép `object × material`** (ví dụ `Aerosol` → `aerosol_cans`; `Box/Card/Tray/Crate` + `Paper/Cardboard` → `cardboard_packaging`; `Bottle` + `Plastic` → `plastic_soda_bottles`/`plastic_detergent_bottles`). Công sức duyệt thấp, không cần đăng nhập.
- **pLitterStreet (CC BY 4.0, >13.000 ảnh đường phố tại VN, Thái Lan, Sri Lanka):** Có sẵn COCO bbox cho các lớp mịn `Plastic Bag`, `Bottle`, `Cup`, `Straw`. Rất hợp bối cảnh Đông Nam Á cho `plastic_shopping_bags` và `plastic_straws`, nhưng phải lọc chặt crop nhỏ/mờ từ camera gắn xe.

### Hạng 6 — Các nguồn chuyên biệt theo nhóm đơn lẻ (bổ trợ)
- **[Fashionpedia](https://fashionpedia.github.io/) (CC BY 4.0):** Rất lớn cho `shoes` và `clothing`, ảnh đời thực có mask/bbox. Lệch miền ở chỗ trang phục đang mặc trên người / còn mới, không phải rác dệt may.
- **[Corrugated Cardboard Boxes Dataset](https://github.com/chanllon/corrugated-cardboard-boxes-dataset) (GitHub, ICASSP 2024):** Ảnh smartphone chụp thùng carton nguyên và móp/rách tại trạm giao hàng → rất sát `cardboard_boxes` đời thực. Thiếu file `LICENSE` chuẩn (chỉ nêu trích dẫn nghiên cứu).
- **[CLICK Trash Dataset](https://data.mendeley.com/) (Mendeley Data, 2026 — 1.126 ảnh, 2.213 polygon, 3072×3072):** Ảnh rác ngoài trời trên đất/cỏ/lá, có lớp `Paper Cup`, `Plastic Bag`, `Cardboard`, `Crumbled Paper` (`office_paper`), `Metal Can`, `Plastic Bottle`, `Slippers`. Cần xác minh license chính thức trước khi dùng.
- **[Voxel51/food-waste-dataset](https://huggingface.co/datasets/Voxel51/food-waste-dataset) (HF, MIT, 375 ảnh):** Ảnh đĩa thức ăn trước/sau khi ăn (dùng ảnh sau khi ăn cho `food_waste`), quy mô nhỏ nhưng giấy phép MIT sạch, tải trực tiếp.
- **[FDPWaste](https://zenodo.org/records/16724099) (Zenodo, CC BY 4.0 — hiện đang `restricted`):** 3.985 ảnh độ phân giải cao gồm `Plastic Box`, `Paper Box`, `Paper Cup`, `Plastic Cup`, `Box Lid`, `Cup Lid`. **Đáng theo dõi** khi bài báo được công bố mở khóa vì đánh trúng 3 lớp khó nhất (`plastic_food_containers`, `paper_cups`, `plastic_cup_lids`).
- **Nguồn KHÔNG khuyến nghị ưu tiên:** [Objects365](https://www.objects365.org/) (ảnh thuộc Flickr ToS, cấm phân phối lại, rủi ro pháp lý cao hơn OIDv7/LVIS); các bộ Kaggle `Plastic Waste Image Dataset` / `Visual Plastic Type Recognition` (không minh bạch quyền từng ảnh, nghi trùng nguồn web cũ); và **Pexels / Pixabay / Unsplash** (điều khoản cấm dùng cho ML/AI training).

---

## 4. Các lớp vẫn thiếu nguồn nghiêm trọng & Khuyến nghị

### 7 lớp mịn khó đạt mục tiêu +300–800 ảnh đời thực từ nguồn mở hiện có
1. **`coffee_grounds`** (chỉ ~20–40 ảnh khả dụng từ Commons; không có trong OIDv7/LVIS/FloatWaste).
2. **`disposable_plastic_cutlery`** (rất ít ảnh sạch; OIDv7/LVIS lẫn dày đặc dao thìa kim loại).
3. **`styrofoam_cups`** & **`styrofoam_food_containers`** (chỉ có nhánh `Polystyrene` pha lẫn mút xốp đóng gói ở OIDv7 và rác xốp trôi sông ở FloatWaste).
4. **`plastic_cup_lids`** (nguồn mở gần như chỉ có `DH_lid` của FloatWaste nền nước, lẫn nắp chai).
5. **`office_paper`** (ảnh giấy trắng đời thực rất khó tách khỏi tờ rơi/bản scan/sách báo trên web).
6. **`steel_food_cans` vs `aluminum_food_cans`** (không có bộ mở quy mô lớn nào ghi rõ chất liệu thép vs nhôm cho từng lon thực phẩm, và mắt thường khi duyệt cũng không xác minh chắc được như `external-data-round2.md` đã ghi nhận).

### Khuyến nghị hành động tiếp theo
1. **Chuyển hướng đánh giá ưu tiên sang hệ 15 lớp ([class_groups15.csv](../../decisions/class_groups15.csv)) song song giữ nhãn 30 lớp ở kho dữ liệu:** Gộp thành 15 lớp giải quyết ngay 4 nút thắt bất khả thi (`steel/aluminum_food_cans` → `metal_cans`, `disposable_plastic_cutlery + plastic_straws` → `straws_cutlery`, `eggshells + food_waste` → `food_waste`, `styrofoam_cups + paper_cups` → `disposable_cups`).
2. **Đợt thu thập mịn ưu tiên 1 (ROI cao nhất, pháp lý sạch nhất):**
   - Tải **file CSV metadata** của **Open Images v7 `train`** (không tải cả kho ảnh) để đếm chính xác số ảnh cho 12 MID mới (`Tea bag`, `Eggshell`, `Laundry detergent`, `Bleach`, `Bin bag`, `Shopping bag`, `Polystyrene`, `Leftovers`, `Compost`, `Take-out food`, `Cardboard box`, `Cardboard packaging`, `Hair spray`, `Cooking spray`, `Drinking straw`).
   - Tải **file JSON annotation** của **LVIS v1.0** để đếm chính xác và lấy danh sách ảnh CC-licensed cho `aerosol_can`, `tea_bag`, `detergent`, `dishwasher_detergent`, `straw_(for_drinking)`, `Dixie_cup`.
   - Khai thác lại nhãn `object × material` của **BowerApp** (MIT) cho `aerosol_cans` và `cardboard_packaging`.
3. **Đợt thu thập mịn ưu tiên 2 (bổ sung cho nhóm xốp/nắp/bã cà phê):**
   - Đọc JSON COCO của **FloatWaste** (CC BY 4.0) để lấy chọn lọc crop `D_polystyrene`, `DH_lid`, `M_aerosol`, `H_utensil` (áp bộ lọc kích thước + độ nét + duyệt mắt chặt do nền nước).
   - Chạy bổ sung **Wikimedia Commons** (tuân thủ `robots.txt` và backoff) riêng cho 3 lớp hiếm nhất: `Category:Coffee_grounds`, `Category:Egg_shells`, `Category:Spray_cans`, `Category:Plastic_cutlery`.
4. **Với `coffee_grounds` (và phần thiếu của `tea_bags`, `styrofoam_*`):** Nếu sau khi kiểm đếm OIDv7 + LVIS + Commons vẫn dưới +100 ảnh sạch/lớp, giải pháp thực tế nhất là **tự chụp bổ sung 100–200 ảnh smartphone đời thực** (nhiều góc, nhiều bối cảnh bếp/thùng rác) thay vì cố scrape web nhiễu nhãn và vi phạm bản quyền.
