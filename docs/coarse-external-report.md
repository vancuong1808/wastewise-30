# Ảnh ngoài chỉ có nhãn nhóm — C1

Ngày kiểm tra: 20/12/2026. **Chưa nhập vào train, chưa chạy C2.** Đây là ứng viên qua bộ lọc kỹ thuật, còn chờ người dùng duyệt lưới ảnh; không giả định mọi ảnh đã được duyệt mắt. Tất cả `split=train`, `split_policy=train_only`; không gán nhãn 30 lớp.

## Kiểm chứng nguồn gốc

- [GreenSnap](https://huggingface.co/datasets/AhmedKhaled391/GreenSnap-7class-waste): cây file gốc có **14571 ảnh**, train 10268 / valid 2153 / test 2150; số lớp/crop không phải số ảnh độc lập. Card và LICENSE là giấy phép tổng hợp, không phải giấy phép chung cho mọi ảnh. Chỉ nhận prefix `dw_` (3733 ảnh, nguồn Drinking Waste CC0 theo [tác giả gốc](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)) và `bower_` (1300 ảnh, [card Bower MIT](https://huggingface.co/datasets/BowerApp/bower-waste-annotations)). Không bịa tác giả/URL cấp ảnh khi nguồn không cung cấp; manifest giữ URL file upstream, revision và nhánh nguồn.
- GreenSnap: Glass/Glassware → glass; Cardboard → cardboard; Paper → paper; Plastic → plastic; Can → metal; Tissue bỏ. Glassware gộp theo vật liệu, không khẳng định có thể tái chế chung với chai lọ. Loại TACO, synthetic, zoom dẫn xuất và nhánh không xác minh được nguồn/quyền từng ảnh (COCO/LVIS/Openverse/team/Roboflow gốc). Không coi ảnh nền đời thực là ảnh rác đã dùng.
- [SWiM3 gốc](https://github.com/Burhan-Ahmed/SWiM3-Dataset): README công bố 6429 nhưng cây `Dataset/Images` thực có **6363 ảnh**, **3253 `_aug`**, còn **3110** tên không có `_aug`; không cộng `Old_version` và `Splitted_Dataset` lặp. Annotation gốc chỉ có ID 0/1/2, khớp `data.yaml` Plastic/Paper/Metal, **không khớp classes.txt 10 lớp**. Vì Plastic mô tả cả cốc giấy và Paper gồm wood/carton, chỉ ID2 Metal → metal; loại ID0/1 vì thiếu nhãn con. Không suy ra Cup/Carton/Wood từ tên ảnh.
- SWiM3 cho phép nghiên cứu/giáo dục trong README, **không có LICENSE chuẩn, không có nguồn/tác giả từng ảnh**. Không gọi là CC0/MIT hay nguồn mở không hạn chế. Mẫu đầu có ảnh chai nền trắng và ảnh nén nặng, nên chưa xác nhận tuyên bố tất cả là ảnh smartphone tự chụp. Loại `_aug` không chứng minh mọi biến đổi không ghi tên đã biến mất; các crop có nguồn mơ hồ cần tiếp tục duyệt.

## Số crop theo nhóm

| Nguồn | Nhóm | Bbox ánh xạ trước lọc ảnh | Sau size/blur/overlap | Loại trùng | Loại duyệt mẫu | Còn lại chờ duyệt |
|---|---|---:|---:|---:|---:|---:|
| greensnap | cardboard | 431 | 404 | 1 | 0 | 403 |
| greensnap | glass | 1467 | 981 | 1 | 0 | 980 |
| greensnap | metal | 1122 | 821 | 2 | 0 | 819 |
| greensnap | paper | 48 | 40 | 0 | 6 | 34 |
| greensnap | plastic | 2566 | 1878 | 9 | 0 | 1869 |
| swim3 | metal | 2929 | 1134 | 411 | 1 | 722 |

Tổng **4827 crop**, từ **4241 ảnh cha**. Không diễn giải crop là ảnh chụp độc lập. Organic/clothes_shoes/styrofoam không được bổ sung trong lần này.

| Nguồn | Ảnh cha có crop trước dedup | Ảnh cha có crop còn lại | Ảnh cha mất toàn bộ crop vì guard/duyệt mẫu | Crop trùng bị loại |
|---|---:|---:|---:|---:|
| greensnap | 3924 | 3917 | 7 | 13 |
| swim3 | 736 | 324 | 412 | 411 |

## Quy tắc và kiểm tra

- Crop bbox YOLO, clip theo biên; cạnh ngắn trước resize >=96 px. Chuẩn bị RGB 256×256 bằng resize giữ tỉ lệ + center crop như pipeline. Loại EXIF có thể làm lệch bbox, lớp không khớp, bbox có >=10% diện tích thuộc annotation vật liệu khác và Laplacian variance <20 trên ảnh xám 256×256. Ngưỡng mờ là heuristic cố định, không bảo đảm phát hiện mọi ảnh mờ/synthetic.
- Guard đối chiếu **28434 file cũ**: toàn bộ raw core, package active (gồm val/test), external trước và external2. SHA-256 file và NCC xám 64×64 đã trừ trung bình, chuẩn hóa L2 >=0.97, kể cả lật ngang; so full parent/bbox/delivered crop với full FOV/center crop reference. So toàn bộ ứng viên với nhau theo block CPU, không dùng CLIP để cắt trước các cặp.
- Nếu một crop/ảnh cha nối tới reference cũ, loại cả nhóm crop cùng cha và nhóm gần trùng nối với nó. Các crop khác nhau cùng ảnh cha không bị coi tự động là cùng một crop; parent_id được giữ để không chia qua các tập. Nhóm crop gần trùng có nhãn vật liệu mâu thuẫn bị loại cả nhóm, không chọn tùy tiện nhãn đầu tiên. `nearest_existing_corr` chỉ là điểm với kho cũ; duplicate_new_crop trỏ tới đại diện thành phần liên thông, có thể nối gián tiếp. Guard không chứng minh vắng mọi bản cắt/xoay/phối cảnh mạnh.
- SHA các manifest active và split trước/sau không đổi; fingerprint val/test **66e614e382c1**, không sửa val/test hay đóng gói dataset đang train. Chỉ xử lý cục bộ CPU, không gọi Colab.

### Loại ở bước metadata (ảnh)

- greensnap: derived_zoom: 560.
- greensnap: source_or_per_image_rights_unverified: 7171.
- greensnap: synthetic: 1487.
- greensnap: taco_source: 320.
- swim3: explicit_augmentation: 3253.
- swim3: visual_probe_uncertain_material_product_display: 1.

### Loại ở bước crop/ảnh

- greensnap: crop_short_edge_below_96: 1258.
- greensnap: exif_orientation_bbox_uncertain: 1.
- greensnap: laplacian_variance_below_20: 148.
- greensnap: overlapping_other_material: 104.
- swim3: ambiguous_3class_material_mapping: 5675.
- swim3: crop_short_edge_below_96: 1624.
- swim3: laplacian_variance_below_20: 110.
- swim3: overlapping_other_material: 61.

### Loại trùng (crop)

- greensnap: duplicate_new_crop: 13.
- swim3: duplicate_new_crop: 411.

**Có 410 crop SWiM3 nối gần trùng với nhánh Drinking Waste của GreenSnap.** Vì vậy nhận định trong khảo sát cũ rằng SWiM3 độc lập hoàn toàn là không được dữ liệu này ủng hộ. Các bản GreenSnap nguồn CC0 được ưu tiên giữ trước trong cùng thành phần trùng; không cộng hai bản làm quan sát mới. Không tìm thấy match kho cũ ở ngưỡng guard trong lần này không chứng minh mọi bản cắt/xoay mạnh đã được phát hiện.

### Duyệt mẫu trực tiếp

Đã xem 6 lưới, 240 crop đầu ra, cùng 18 ảnh cha SWiM3 ở bước thăm dò. Mẫu cho thấy nhiều vật còn mới, crop gần nhãn hàng và nhiều góc của cùng kiểu lon; không kết luận mọi ảnh là rác đã dùng hay quan sát độc lập. Nhãn paper có một số bao bì khó phân biệt giấy/bìa; metal SWiM3 có ít nhất một crop chai nhựa bị gán nhãn sai. Các mẫu không chắc được loại, lý do từng ID ở `audit/visual_review.csv`. Mẫu không phát hiện rõ ảnh dựng không chứng minh toàn bộ kho không còn synthetic không ghi tên. Cần duyệt tiếp trước C2.

- greensnap: ambiguous_paper_vs_packaging_material: 6.
- swim3: plastic_bottle_or_mixed_material_not_clear_metal: 1.

## Lưới để duyệt mắt

Mỗi lưới lấy mẫu tái lập tối đa 40 crop/nguồn/nhóm; CSV mẫu đầy đủ có ID và vị trí. Không coi kiểm tra mẫu là duyệt toàn bộ kho. C2 mặc định tắt và chưa chạy.

- [greensnap / cardboard](report/coarse-external/greensnap-cardboard.jpg)
- [greensnap / glass](report/coarse-external/greensnap-glass.jpg)
- [greensnap / metal](report/coarse-external/greensnap-metal.jpg)
- [greensnap / paper](report/coarse-external/greensnap-paper.jpg)
- [greensnap / plastic](report/coarse-external/greensnap-plastic.jpg)
- [swim3 / metal](report/coarse-external/swim3-metal.jpg)

## C2 — đã viết mã/test, chưa chạy

`training/make_coarse_notebook.py` tạo **riêng** `training/waste30-coarse-resnet.ipynb`; không đổi notebook clean mà bộ điều phối A/B đang đọc. Model và cell chia val/test giống bản clean. Cờ `WASTE30_COARSE_EXTRA` mặc định 0; bật cần `WASTE30_HIER=1`, lambda >0, cosine, không SAM/MIX. `WASTE30_COARSE_MANIFEST` chọn manifest; loader hỗ trợ đường dẫn tương đối theo vị trí manifest và chỉ nhận split=train/train_only thuộc 8 nhóm. Chưa đóng gói/upload nguồn này lên Colab.
Loss lớp weighted/smoothed CE30 chỉ tính trên hàng có nhãn lớp hợp lệ; hàng nhãn nhóm dùng sentinel -100 và không có gradient từ CE30. CE8 tính trên cả fine/coarse, nhân lambda. Các nhãn nhóm của ảnh fine phải khớp mapping. Batch toàn coarse cũng có loss hữu hạn và gradient nhóm; lambda=0 khôi phục loss fine-only.
Sampler mặc định 25 coarse +103 fine /128 =19,53% (không vượt 20% ở bất kỳ batch nào), coarse lấy có hoàn lại, fine xáo trộn không lặp trong epoch và bỏ phần dư. Với 8071 fine, có **78 bước/epoch thay vì 63** của baseline; cần tính khác biệt ngân sách này khi thiết kế ablation C2 sau. Norm/class weight/val/test chỉ dùng fine như cũ. Config ghi số ảnh coarse, SHA manifest, quota và steps/epoch.
Test cục bộ: `clean-env/python -X utf8 training/test_coarse_extra.py` kiểm mask, loss thủ công, gradient, all-fine bằng loss cũ, batch quota, sampler tái lập, manifest và collation. Đây là test tensor/dataloader CPU, không train mô hình. C2 chưa có kết quả accuracy.

Manifest: `decisions/coarse_external_manifest.csv`. Ảnh và audit: `E:/cnntention-data/coarse-external/` (không vào git). Audit giữ image_plan, metadata/preparation exclusions, candidates, reference_index/views, dedup.csv, số liệu, revision, giấy phép và visual_samples. Replay: `clean-env/python -X utf8 src/prepare_coarse_external.py --stage all` sau khi tải các file trong image_plan bằng sparse checkout/LFS. Không commit/push.
