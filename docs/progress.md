# Tiến trình và quyết định

Cập nhật lần cuối: 2026-12-18. Giải thích nền tảng cho người mới: [`project-guide.md`](project-guide.md). Số liệu chi tiết: [`results.md`](results.md).

## Baseline chính để so sánh

**ResNet-50, cosine 100 epoch, 3 seed (42 / 123 / 777), data `full`, không Mixup/CutMix, không SAM, không early stop: val macro-F1 ~74,9; test accuracy ~75,1; test macro-F1 73,41 ± 0,23.** Mọi cải tiến chỉ được gọi là cải tiến khi hơn baseline này (khoảng +2 điểm val macro-F1 và thắng cả 3 seed, cùng công thức và cùng seed). Kết quả 80 epoch chỉ dùng để chọn mô hình và làm tham chiếu.

## Trạng thái hiện tại

| Hạng mục | Trạng thái |
|---|---|
| Bộ dữ liệu `waste30-clean` (10.448 ảnh), split `66e614e382c1` | Xong |
| Ablation dữ liệu (ResNet-18, 1 seed) | Xong. Chọn `full` |
| ResNet-18/34/50, 80 epoch, 3 seed | Xong |
| ResNet-50, cosine 100 epoch, 3 seed (baseline chính) | **Xong**: test macro-F1 73,41 ± 0,23 |
| ResNet-18/34, cosine 100 epoch, 3 seed | **Đang chuẩn bị kernel Kaggle** (chưa chạy) |
| Mixup/CutMix + SAM, hai đợt, trên ResNet-50, 3 seed | Xong, kết quả âm |
| Code các nhánh A/B/C và kernel | Xong, chưa đẩy, chưa train |
| Train nhánh A (ablation) / B / C | Chưa chạy |

## Nhật ký quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 12-12 | Dùng data `full` (core + external + stylized + worn + restored) | Ảnh ngoài giúp khoảng 2 điểm; nhóm nhỏ nằm trong nhiễu |
| 12-14 | Bỏ ngân sách 20 epoch | Chưa hội tụ (train acc ~60%) |
| 12-14 | Chọn ResNet-50 làm mô hình để cải tiến | Hơn R18/R34 khoảng 3 điểm, McNemar có ý nghĩa ở phần lớn seed |
| 12-15 | Thử hai đợt (LR finder) | Thua rất nhiều; LR finder chạy trên mô hình chưa hội tụ nên chọn LR quá thấp |
| 12-15..17 | Mixup/CutMix + SAM và hai đợt (LR 3e-4), ResNet-50, 3 seed | Cả hai không thắng baseline cùng điều kiện |
| 12-17 | Baseline chính chuyển sang **cosine 100 epoch** | +2 điểm so với 80 epoch trên cùng seed |
| 12-18 | Seed 777 của baseline chạy trên Colab (T4, 67 phút) | Kaggle hết quota tuần |
| 12-18 | **Hai cách huấn luyện mới chỉ thử trên ResNet-50, không thử trên R18/R34** | R50 là mô hình tốt nhất và là mô hình sẽ cải tiến; hai cách đã không giúp ở R50 nên chạy ở R18/34 không đổi quyết định, tốn nhiều giờ GPU |
| 12-18 | **R18/R34 chạy đúng công thức baseline (cosine 100, 3 seed)** | Để bảng baseline cuối cùng chung một giao thức cho cả ba mô hình |

## Lưu ý khi đọc kết quả
- Hai kernel Kaggle từng bị chết sau khoảng 5 giờ (`Kernel died`, không có lỗi Python). Từ đó mỗi kernel nên chạy dưới khoảng 4,5 giờ phiên; các seed 777 của Mixup/CutMix + SAM và hai đợt được chạy lại riêng. Trong `results/upgrade-resnet50/*-seed42-123/` còn history dở dang của seed 777; dùng thư mục `*-seed777`.
- Mọi hệ số tốc độ của mô hình mới trong tài liệu nghiên cứu là ước lượng, ngoại trừ các số đo ghi rõ trên RTX 3050.

## Việc tiếp theo
1. Chạy ResNet-18 và ResNet-34, cosine 100 epoch, 3 seed (Kaggle); gộp bảng baseline ba mô hình ở giao thức cuối.
2. Nhánh A: ablation trên seed 42 (ResNet-D, ECA, chính quy hoá, đầu GeM + đa tỉ lệ), rồi ghép.
3. Nhánh B: RegNetY-4.0GF, 1 seed sàng lọc.
4. Nhánh C: InceptionNeXt-T trước, CvT-13 sau (chậm hơn nhiều).
5. Ứng viên nào hơn baseline khoảng 2 điểm val trên seed 42 mới chạy seed 123 và 777; kết luận theo quy tắc trong mục 6 của hướng dẫn.
