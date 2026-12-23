# Dataset v2 — 15 nhãn

**Chỉ dựng dữ liệu cục bộ, chưa train. Không thay dataset/split mà Colab đang dùng.**

Mapping chuẩn: `decisions/class_groups15.csv`; coffee_grounds/eggshells vào food_waste; glass_bottles tách glass_jars. Không dùng bảng mô tả cũ để ghi đè mapping.

## Tồn kho train trước/sau

| Nhãn 15 | Train cũ | Bổ sung sạch | Train v2 | So mốc 800 |
|---|---:|---:|---:|---|
| aerosol_cans | 253 | 38 | 291 | còn thiếu 509 |
| cardboard | 545 | 79 | 624 | còn thiếu 176 |
| clothing_shoes | 885 | 276 | 1161 | đạt |
| disposable_cups | 513 | 6 | 519 | còn thiếu 281 |
| food_containers | 819 | 5 | 824 | đạt |
| food_waste | 742 | 2 | 744 | còn thiếu 56 |
| glass_bottles | 247 | 194 | 441 | còn thiếu 359 |
| glass_jars | 467 | 29 | 496 | còn thiếu 304 |
| metal_cans | 694 | 7 | 701 | còn thiếu 99 |
| paper | 951 | 4 | 955 | đạt |
| plastic_bags | 473 | 35 | 508 | còn thiếu 292 |
| plastic_bottles | 500 | 15 | 515 | còn thiếu 285 |
| plastic_detergent_bottles | 288 | 3 | 291 | còn thiếu 509 |
| straws_cutlery | 463 | 3 | 466 | còn thiếu 334 |
| tea_bags | 231 | 5 | 236 | còn thiếu 564 |

Train **8772** =8071 cũ +**701** bổ sung. Val **1193**, test **1181** giữ nguyên ảnh byte-identical và đường dẫn canonical; chỉ ánh xạ nhãn30→15. Fingerprint **66e614e382c1**. Mốc800–1500 là mục tiêu tham khảo, không nhân ảnh hay nới điều kiện nhãn/quyền để đạt số.

## Nguồn và cách đếm

| Nguồn bổ sung | Crop nhận | Ảnh cha |
|---|---:|---:|
| bower_v2 | 33 | 33 |
| clothing_cc0_round2 | 276 | 276 |
| coarse_bower | 40 | 37 |
| coarse_drinking_waste | 20 | 20 |
| commons_round2 | 39 | 39 |
| commons_v2 | 7 | 7 |
| floatwaste | 6 | 6 |
| lvis_minival | 4 | 2 |
| lvis_train_mdetr | 41 | 35 |
| openimages_v7_train | 235 | 235 |

“Bổ sung” được tính so với8071 train baseline: **315** từ external2 đã duyệt, **60** từ coarse cũ phân loại lại, **326** từ các nguồn mịn thu trong đợt này. Không cộng các ảnh/crop bị loại vào kích thước dataset.

## Kiểm chứng và giới hạn

- Kho cũ 8071 train được giữ nguyên theo split đã chốt, gồm cả các domain/style cũ. Quyền nguồn legacy kế thừa hồ sơ hiện có, không tự biến thành giấy phép mới hay khẳng định đã audit từng ảnh web trong lõi. Các ảnh bổ sung được lưu nguồn/URL/giấy phép/nhãn mịn/bbox riêng; ảnh stock từ Pexels/Pixabay/Unsplash bị chặn. Không nâng giấy phép compilation thành quyền từng ảnh.
- External2: kiểm tra lại315 ảnh đã duyệt trước đó qua guard v2; số thực nhận ở bảng nguồn, không đếm là ảnh vừa tải từ Internet. Crop coarse chỉ dùng các trường hợp được xác nhận riêng trong coarse-refinement.csv: không gán toàn bộ plastic thành bottle, không gán caps thành cans, bỏ paper và nguồn SWiM3 chưa có quyền đủ rõ. Lon lặp được cap3 theo proxy/bối cảnh, không khẳng định proxy là ID vật lý.
- Bower MIT theo card gốc, không có tên photographer cấp ảnh thì để trống. LVIS annotation không tự cấp quyền COCO/Flickr: chỉ giữ ảnh có license phù hợp theo metadata gốc; nhiều caption MDETR là âm, chỉ đếm bbox dương. FloatWaste nước/mờ/nhãn-vật liệu mâu thuẫn bị lọc chặt; Fashionpedia không có CC BY chung cho mọi ảnh, nhánh stock/quyền chưa rõ không nhận.
- Guard so với **37502 file reference** core/external/external2/coarse và ảnh cha coarse: SHA256 + NCC xám64×64 chuẩn hóa >=0.97, kể cả lật; so full ảnh cha, full bbox và center crop. Chỉ miễn đúng ảnh coarse/external2 đang cố ý tái dùng và ảnh cha xác định của nó; vẫn so với các reference khác. Không blanket-exempt cả nguồn. Cụm nối tới ảnh cũ và nhãn15 mâu thuẫn bị loại; các crop khác nhau trong một ảnh vẫn có parent_id chung. Guard không chứng minh vắng mọi bản xoay/cắt/phối cảnh mạnh.
- Ảnh mới cạnh ngắn>=96, Laplacian variance>=20 (heuristic cố định), tối đa3 crop mỗi parent/object proxy. Crop tải mới và coarse được cắt lại từ ảnh cha theo native bbox để giữ dáng vật. External2 giữ PNG256 đã duyệt trước, ghi bbox/kiểu biến đổi riêng; ảnh legacy được chép nguyên byte. Lưới là mẫu để duyệt tiếp, không phải tuyên bố mọi nguồn hoàn hảo.

## Các loại trừ

- bower_v2: laplacian_variance_below_20: 1.
- coarse_bower: final_visual_narrow_neck_food_bottle_not_jar: 2.
- coarse_refinement: Coarse plastic cannot reliably distinguish all fine30 uses; exclude entire pool rather than relabel packaging as bottles: 1869.
- coarse_refinement: Drop per dataset-v2 brief: 34.
- coarse_refinement: Not individually confirmed in this conservative pass, ambiguous material/use, or diversity cap; no blanket coarse relabel: 2140.
- coarse_refinement: Quarantine: no per-image origin/standard license; only research/education statement; do not upgrade to open ML image rights: 722.
- commons_v2: wild_bird_shell_scene_outside_food_waste_domain: 3.
- floatwaste: laplacian_variance_below_20: 2.
- lvis_train_mdetr: final_visual_wine_decanter_not_beverage_bottle: 1.
- openimages_v7_train: 7UP beverage can, not a plastic soda bottle.: 1.
- openimages_v7_train: Beer souvenir cup; rigid plastic versus paper cannot be established; reject uncertain material.: 1.
- openimages_v7_train: Coffee-cup image-level label: ceramic/reusable vessel, non-target scene, or paper material not established.: 96.
- openimages_v7_train: Container material/use not clear or food/people dominate; paper/metal boxes and mixed restaurant scenes cannot be called plastic from Lunchbox tag: 46.
- openimages_v7_train: Crop review rejected: object cut off/poorly isolated, too dark/occluded, or fine label not sufficiently certain.: 100.
- openimages_v7_train: Illustration/painting of a cup, not an ordinary photograph.: 1.
- openimages_v7_train: No clearly dominant plastic carrier/grocery bag: material/use ambiguous, small food wrapper/ziplock, paper bag, or unrelated/mixed scene: 69.
- openimages_v7_train: No clearly dominant verified refuse-bag target, wrong bag type, too dark or clutter/people/unrelated scene dominates: 56.
- openimages_v7_train: No confidently identifiable dominant plastic water/soda bottle or paper cup at native size; material, contents, or object scale uncertain.: 133.
- openimages_v7_train: No dominant clearly plastic straw region of usable width: drink/person dominates, material uncertain, target too thin/small or unrelated scene: 78.
- openimages_v7_train: Not unambiguous discarded food: plated/stored/still-edible meal, people or tiny plate residues; Leftovers tag alone does not prove waste: 53.
- openimages_v7_train: PAM_sequence_low_diversity_and_source_cuts_can_shape: 2.
- openimages_v7_train: PAM_shelf_sequence_visual_diversity_cap_3: 9.
- openimages_v7_train: Small partly hand-occluded disposable-looking cup; paper versus foam/plastic uncertain.: 1.
- openimages_v7_train: Soda label visible but source photo clips bottle top/base; crop is mostly label rather than bottle form.: 1.
- openimages_v7_train: Title and appearance identify slanted trash can, not paper cup.: 1.
- openimages_v7_train: Viewed: no clear sufficiently large principal glass beverage bottle/food jar; scene/other object, craft/drink/specimen jar, illustration/catalog ambiguity, occlusion or clutter.: 370.
- openimages_v7_train: Water brand visible but bottle crop is soft-focus and clipped; reject quality.: 1.
- openimages_v7_train: final_native_zoom: coffee_serving_pitcher_not_food_jar: 1.
- openimages_v7_train: laplacian_variance_below_20: 2.
- openimages_v7_train: painting_still_life_not_real_photo: 1.
- openimages_v7_train: tea_bag_absent_or_too_small_inside_cup: 3.
- openimages_v7_train: visual_review: target absent/tiny, occluded, cluttered, repurposed, illustration, or fine material/use uncertain: 134.

## Kiểm chứng nguồn gốc (đợt 1)

- **Open Images v7:** quét toàn bộ CSV nhãn người xác nhận (Confidence=1), đối chiếu metadata CC BY +author của tập train dense chính thức; không tải cả9 triệu ảnh. [Trang tải chính thức](https://storage.googleapis.com/openimages/web/download_v7.html), [CVDF công bố mirror1.743.042 ảnh train dense](https://github.com/cvdfoundation/open-images-dataset). Metadata đầy đủ image_ids được cache nhưng tuyển ảnh chỉ trên dense có trong mirror; không suy số trong tập con này thành tổng số ảnh khả dụng trên Internet. MID/category lưu trong oid_classes.csv; ảnh-level label có thể sai hoặc vật quá nhỏ, nên phải duyệt từng ảnh và bbox.
- **Bower:** [card và licensing MIT](https://huggingface.co/datasets/BowerApp/bower-waste-annotations#licensing-information), revision d76ea26fd69100d6ceac985721e4e1aba2ebc4cd. Card nói1440 ảnh nhưng parquet thực có1578 ảnh/2546 bbox. 44 crop mới đủ điều kiện sơ bộ được duyệt,34 candidate trước guard. Dataset card là bằng chứng quyền cấp dataset; không có per-image photographer/URL thì để trống, không bịa attribution.
- **LVIS/COCO:** [TensorFlow LVIS builder](https://www.tensorflow.org/datasets/catalog/lvis), [GLIP artefact phát hành](https://huggingface.co/GLIPModel/GLIP/tree/main/mdetr_annotations), [COCO](https://cocodataset.org/#download). Chỉ giữ license 4(CC BY2)/5(CC BY-SA2) từ metadata COCO gốc; giấy phép annotation không thay giấy phép ảnh. Minival:4 candidate; bản MDETR train:62 crop kiểm mắt →42 candidate (36 chai,6 cốc giấy), không coi caption âm là bbox dương. Bản derived chưa chứng minh bao phủ100% annotation LVIS gốc. Host FB gốc có robots Disallow nên không tải ở đó; dùng artefact do GLIP phát hành độc lập, không đổi host để né từ chối truy cập.
- **FloatWaste:** [card gốc CC BY4](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste), revision1e45b63020f811f07c158e3d63cdb9a4d5da649b. Metadata7906 ảnh/27583 bbox/25 lớp; không map theo tên P_foodcontainer/P_cardboard vì attributes vật liệu có thể khác trực giác. 24 ảnh được tải/duyệt,8 candidate trước guard; nền nước và mờ vẫn là domain gap.
- **Fashionpedia:** [điều khoản gốc](https://fashionpedia.github.io/home/data_license.html) phân biệt quyền annotation và ảnh; không có CC BY chung cho mọi ảnh. 386 bbox có metadata CC/size sơ bộ được cách ly vì chưa đủ attribution/nguồn từng ảnh và có nhánh stock. Không nhận ảnh ở đợt này; clothing_shoes đã có nguồn cũ/external2.
- **Wikimedia Commons:** [quy tắc tái sử dụng](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia); URL File, tác giả và license từng ảnh được ghi trong manifest. Đợt đầu20 ảnh→6 candidate; sau429đã chờ đủ Retry-After600 giây, retry cùng UA/host,1 stream>=3 giây/request,14 ảnh→4 candidate, không429 lần hai. Main loại3 vỏ trứng chim ngoài thiên nhiên vì khác miền food_waste; ảnh lab cutlery/tea mới chưa phải rác bẩn. Không API/path bị robots cấm, không đổi danh tính để né giới hạn.
- **Coarse cũ:** đã ghi quyết định cho cả4827 crop;62 candidate gồm36glass (26 chai,10lọ),19 bao bì cardboard,7 lon cócapđa dạng. Nhựa1869 không có fine subtype đáng tin nên không nhận; SWiM3 metal722 cách ly vì quyền/per-image provenance chưa đủ; paper34 loại. Đây là lựa chọn bảo thủ sau duyệt, không tuyên bố các crop còn lại đều sai.

Các số candidate là **trước** blur/native-size/SHA/NCC của builder; số nhận cuối ở bảng nguồn. CC BY/SA giữ license URL/author nếu nguồn cung cấp; đây không phải đợt tái cấp phép dataset thành một giấy phép chung.

Open Images: tải **1395 ảnh** chọn lọc, quyết định mắt **1395**, nhận qua mắt **237** trước guard. Thống kê MID chính xác ở `audit/oid-v2-counts.json`, từng ảnh ở `oid-v2-review.csv`; không nhận ảnh chỉ vì nguồn gắn nhãn.

| Nhóm OID dự kiến | Ảnh tải |
|---|---:|
| aerosol_cans | 18 |
| cardboard_boxes | 86 |
| cardboard_packaging | 60 |
| eggshells | 1 |
| food_waste | 55 |
| glass_beverage_bottles | 500 |
| glass_food_jars | 120 |
| paper_cups | 100 |
| plastic_detergent_bottles | 11 |
| plastic_food_containers | 51 |
| plastic_shopping_bags | 80 |
| plastic_straws | 80 |
| plastic_trash_bags | 80 |
| plastic_water_bottles | 150 |
| tea_bags | 3 |

## Hồ sơ kiểm chứng nguồn

- `<data-root>/dataset-v2\audit\bower-v2-report.md`
- `<data-root>/dataset-v2\audit\lvis-v2-report.md`
- `<data-root>/dataset-v2\audit\lvis-train-v2-report.md`
- `<data-root>/dataset-v2\audit\source-research-float-fashion.md`
- `<data-root>/dataset-v2\audit\commons-v2-report.md`
- `<data-root>/dataset-v2\audit\commons-v2-extra-report.md`
- `<data-root>/dataset-v2\audit\coarse-refinement.md`
- `<data-root>/dataset-v2\audit\oid-review-glass.md`
- `<data-root>/dataset-v2\audit\oid-review-bottle-cup-notes.md`

## Lưới nhãn mới

Mỗi lưới lấy tối đa40 ảnh bổ sung; nếu nhãn chưa có ảnh bổ sung (ví dụ paper), hiển thị mẫu train cũ và ghi origin=legacy trong audit/v2-visual-samples.csv. Các chỉ số vị trí liên kết tới ID đầy đủ trong CSV này.

- [aerosol_cans](report/dataset-v2/aerosol_cans.jpg)
- [cardboard](report/dataset-v2/cardboard.jpg)
- [clothing_shoes](report/dataset-v2/clothing_shoes.jpg)
- [disposable_cups](report/dataset-v2/disposable_cups.jpg)
- [food_containers](report/dataset-v2/food_containers.jpg)
- [food_waste](report/dataset-v2/food_waste.jpg)
- [glass_bottles](report/dataset-v2/glass_bottles.jpg)
- [glass_jars](report/dataset-v2/glass_jars.jpg)
- [metal_cans](report/dataset-v2/metal_cans.jpg)
- [paper](report/dataset-v2/paper.jpg)
- [plastic_bags](report/dataset-v2/plastic_bags.jpg)
- [plastic_bottles](report/dataset-v2/plastic_bottles.jpg)
- [plastic_detergent_bottles](report/dataset-v2/plastic_detergent_bottles.jpg)
- [straws_cutlery](report/dataset-v2/straws_cutlery.jpg)
- [tea_bags](report/dataset-v2/tea_bags.jpg)

## File bàn giao

- `decisions/dataset_v2_manifest.csv`: **chỉ train**, có nhãn mịn30 +nhãn15, provenance và split=train. Đường dẫn tương đối theo <data-root>/dataset-v2/ready/.
- `<data-root>/dataset-v2/ready/manifest.csv`: đủ train/val/test; assets trong package/, heldout trong splits/val.csv và test.csv; dataset-info.json ghi mapping/fingerprint/count. Chỉ thư mục ready/ là gói bàn giao. staging/, audit/, openimages/ và package/ tạm ở cấp trên giữ cả ảnh loại, tuyệt đối không quét chúng làm train.
- Audit giữ metadata gốc, quyết định từng mẫu, hashes/source exclusions, duplicate evidence và lưới. Giữ nguyên file nguồn/candidate bị loại để kiểm tra; không xóa dataset cũ. Không upload/train/commit/push.

## Phạm vi kết luận

Dataset v2 chưa được train/đánh giá nên **chưa có bằng chứng cải thiện accuracy hay giảm overfit**. Số lượng chưa cân bằng15 nhãn và ảnh sản phẩm sạch/nền nước/studio/lab có thể lệch miền lõi. Không nhân bản hay oversample vào số ảnh báo cáo. Val/test giữ nguyên ảnh giúp so sánh các phiên bản dữ liệu trên cùng bài toán15 nhãn; kết quả6 nhãn/30 nhãn cũ không thể so trực tiếp với accuracy15 nhãn.
Chạy kiểm tra cục bộ: `src/test_build_dataset_v2.py` kiểm mapping, hai định dạng bbox, min-size, license/stock filter, miễn đúng self reference và bắt ảnh lật bằng NCC. Audit final verification kiểm file/hash, coverage reference, train-only additions, cap, mapping và heldout fingerprint. Bộ lọc ảnh tự động là heuristic; bản xoay/phối cảnh và cùng vật khác góc không có ID vẫn có thể sót.
