# Phân tích lỗi của baseline ResNet-50 (cosine 100 epoch, 3 seed)

Dùng file dự đoán trên tập test của 3 seed (42, 123, 777); không cần GPU. Đây là phân tích tương quan, chưa phải thí nghiệm nhân quả.

## 1. Lệch miền (default so với real_world)
Train và test cùng nguồn core (`alistairking`) và cả hai miền đều có trong train (default 2.855, real_world 2.737 ảnh), nên **không có lệch miền giữa train và test trong phần core**.
| Seed | Test default (acc / macro-F1) | Test real_world (acc / macro-F1) |
|---|---|---|
| 42 | 78,9 / 77,1 | 71,5 / 69,6 |
| 123 | 78,9 / 77,0 | 71,0 / 68,4 |
| 777 | 77,9 / 76,3 | 71,7 / 69,7 |
`real_world` thấp hơn khoảng 7 điểm accuracy ở cả 3 seed vì ảnh khó hơn (nền lộn xộn), không phải vì mô hình chưa thấy miền đó.

## 2. Nhãn nhiễu hoặc mơ hồ
- Trong 1.181 ảnh test: đúng ở cả 3 seed 812 (68,8%), sai ở cả 3 seed 220 (18,6%); 135 ảnh bị đoán cùng một nhãn sai ở cả 3 seed (lỗi hệ thống, mang tính nhầm lẫn giữa các lớp giống nhau).
- Phần lớn lỗi **không tự tin**: độ tự tin trung bình của dự đoán sai là 0,5; chỉ khoảng 24–33 trên ~295 ảnh sai có độ tự tin > 0,8.
- **Nghi nhãn nhiễu** (cùng một nhãn sai ở cả 3 seed và độ tự tin trung bình > 0,7): 39 ảnh (3,3% test), danh sách ở `results/analysis/suspected-label-noise-test.csv`. Bỏ chúng thì accuracy tăng khoảng 2,5 điểm (75,3 → 77,8; 75,0 → 77,6; 74,9 → 77,4). Cần xem tay để xác nhận; các cặp hay gặp: chai nước ngọt nhựa ↔ chai nước nhựa, hộp bìa ↔ bao bì bìa, lon nhôm đựng thực phẩm ↔ lon nước ngọt, hộp nhựa đựng thực phẩm ↔ nắp cốc/hộp xốp.
**Kết luận:** nhiễu nhãn giải thích tối đa khoảng 2–3 điểm, không phải khoảng cách ~25 điểm giữa train và test.

## 3. Số lượng dữ liệu theo lớp (tương quan với F1 trung bình 3 seed, mỗi lớp)
| Số ảnh train của lớp | Tương quan với F1 |
|---|---:|
| core (alistairking) | +0,61 |
| core real_world | +0,55 |
| external | −0,43 |
| worn + restored | −0,14 |
| tổng | −0,01 |
Lớp có nhiều ảnh core thì F1 cao hơn; ảnh external không thay thế được ảnh core (tương quan âm có thể do các lớp khó, như quần áo, được bổ sung nhiều ảnh external; chưa kiểm chứng).

## 4. Kết luận và hướng đi
- Lỗi chủ yếu là **thiếu dữ liệu cùng phân phối với test** ở từng lớp và **nhầm lẫn giữa các lớp rất giống nhau**, không phải nhãn nhiễu hay lệch miền.
- Trần thực tế khi bỏ ảnh nghi nhiễu là khoảng 77–78% accuracy, nên mục tiêu val macro-F1 85–90% không đạt được chỉ bằng đổi kiến trúc hay chính quy hoá với dữ liệu hiện tại.
- Chưa kiểm chứng bằng thí nghiệm: đường cong theo lượng dữ liệu (25/50/75/100%) và xem tay 39 ảnh nghi nhiễu.
