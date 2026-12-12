# Audit WasteNet v3 (`danghung1110/wastenet-v3-full`), 2026-12-11

Kiểm tra độc lập bằng `audit_wastenet.py` + `verify_pairs.py` (scratchpad), trên bản tải về 733 MB.

## Đạt
- `split.csv` khớp 100% với file trên đĩa (11.448 ảnh, không thiếu, không thừa, không trùng path). Số lượng khớp README: 8.334 / 1.557 / 1.557.
- Mọi ảnh đọc được, đều RGB, không có ảnh trơn một màu.
- Không có ảnh trùng hoàn toàn (SHA-256 pixel), trong cùng split hay giữa các split.
- `group_id` không có nhóm nào trải qua hai split.
- Val/test chỉ gồm ảnh alistairking (`default` + `real_world`); ảnh ngoài (1.069) chỉ nằm trong train → không làm lệch phép đo.
- 21 nhóm có nhiều nhãn đều là crop `external_field` từ cùng một ảnh hiện trường, nằm hết trong train, không phải lỗi.

## Cần sửa
1. **Rò rỉ gần trùng giữa các split: 38 cặp (tương quan pixel 64×64 ≥ 0,97), ảnh hưởng 12 ảnh test và 10 ảnh val.** Trong đó có ảnh lật ngang (giày, chai tẩy, bình xịt) và ảnh cắt/thêm watermark. Danh sách: `wastenet-v3-leaks.csv`. Sửa: chuyển ảnh val/test bị trùng sang train (hoặc bỏ), rồi gộp nhóm.
2. **dHash 9×8 không dùng được làm tiêu chí gần trùng cho bộ này.** Ảnh studio nền trắng có vật hẹp ở giữa cho dHash trùng nhau dù khác vật (bình xịt và chai Coca-Cola có khoảng cách 0). Phải xác minh bằng tương quan pixel (có xét bản lật) hoặc embedding.
3. **63 ảnh ngoài nhỏ hơn 64 px** (chủ yếu crop TACO). Phóng lên 224 sẽ rất mờ → bỏ, hoặc đặt cạnh ngắn tối thiểu 96 px.
4. **Ảnh ngoài không vuông, kích thước khác nhau** (604 kích thước). Không resize ép thẳng về 256×256 (méo ảnh); dùng resize cạnh ngắn rồi center crop.

## Rủi ro cần đo, chưa phải lỗi
- **Ảnh ngoài tối hơn rõ rệt** (mean RGB ~130 so với ~190 của alistairking) và chiếm tỉ lệ lớn ở vài lớp trong train (`food_waste` 36%, `cardboard_packaging` 31%, `paper_cups` 28%). Model có thể học "ảnh tối/ngoài hiện trường → lớp đó". Cần ablation: train có và không có ảnh ngoài, so điểm trên `real_world`.
- **Test mỏng ở vài lớp:** `steel_food_cans` 30 ảnh, `aluminum_food_cans` 32; `real_world` test chỉ 7 ảnh cho `aluminum_food_cans` và `food_waste`. F1 từng lớp ở các lớp này dao động mạnh theo seed.
- `summary.json` ghi `validation_previously_used_for_training: 994` và 444 ảnh bị cách ly, kể cả ở val/test. Nếu quyết định cách ly dựa trên dự đoán của model thì test sẽ dễ hơn thực tế; nếu chỉ dựa trên kiểm tra nhãn bằng mắt thì không sao.
