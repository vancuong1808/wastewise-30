# Tiến trình và quyết định

Cập nhật lần cuối: 2026-12-23. Giải thích nền tảng cho người mới: [`project-guide.md`](project-guide.md). Số liệu chi tiết: [`results.md`](results.md).

## Baseline chính để so sánh (đã chốt 2026-12-19)

- **Baseline chính: ResNet-50, cosine 100 epoch, weight decay 0,1, 3 seed (42 / 123 / 777), data `full`, không Mixup/CutMix/SAM, early stop patience 20: val macro-F1 75,3 ± 0,5; test accuracy 75,0; test macro-F1 73,5 ± 0,6.** Mọi cải tiến chỉ được gọi là cải tiến khi hơn baseline này (khoảng +2 điểm val macro-F1 và thắng cả 3 seed, cùng công thức và cùng seed).
- **Bảng 3 mô hình cùng một công thức (weight decay 0,1):** ResNet-18 69,3 ± 0,4, ResNet-34 71,1 ± 0,5, ResNet-50 73,5 ± 0,6 (test macro-F1). Thứ tự R50 > R34 > R18 đúng ở cả 3 seed. R18 và R34 không chạy ở weight decay 0,05; đã chốt dùng một công thức duy nhất.
- **Đối chứng khớp công thức cho các thí nghiệm kiến trúc:** ResNet-50 weight decay 0,05 (test macro-F1 73,41 ± 0,23), vì các kernel kiến trúc (A1–A4, H1, B, C) đã chạy với 0,05. Hai bản của R50 bằng nhau trong nhiễu. Kết quả 80 epoch chỉ dùng để chọn mô hình và làm tham chiếu.

## Bài toán mới: 15 nhãn, bộ `waste30-v2r3w` (từ 2026-12-20)

- **Dữ liệu:** 12.709 ảnh (train 10.335, val 1.193, test 1.181), 15 nhãn gộp từ 30 lớp; val/test giữ nguyên split `66e614e382c1`, ảnh thêm chỉ vào train. Kaggle: `cunity/waste30-v2r3w` (public, giấy phép "other", kèm `SOURCES_AND_LICENSES.md`). Báo cáo: [`dataset-v2-report.md`](dataset-v2-report.md).
- **Kiến trúc chốt: SE-ResNeXt-50-D (32×4d)**, 25,56M tham số, cùng công thức baseline (cosine 100 epoch, weight decay 0,1), 3 seed: **val macro-F1 85,45 ± 0,31, test accuracy 85,61 ± 0,22, test macro-F1 84,86 ± 0,18**. Baseline ResNet-50 cùng split (nhánh `feat/waste15-v2r3w-baselines`, 3 seed): test macro-F1 81,24 ± 0,46. Chênh lệch +3,6 điểm macro-F1.
- Đã thử và không dùng: ResNet-D riêng, SE riêng, Res2Net-50, ResNeXt-50 thuần (83,3, 1 seed), DropPath/Dropout, ResNet-101-D (1 seed), Mixup/CutMix + SAM hai pha. SE-ResNet-50-D (3 seed) đạt 83,3.
- Chi tiết: [`results-waste15-se-resnext-d.md`](results-waste15-se-resnext-d.md); giải thích kiến trúc: [`architecture-explained.md`](architecture-explained.md).
- Seed 123 của SE-ResNeXt-50-D và SE-ResNet-101-D lấy số từ log huấn luyện (chưa có file kết quả).

## Trạng thái hiện tại (bộ 30 nhãn `waste30-clean`)

| Hạng mục | Trạng thái |
|---|---|
| Bộ dữ liệu `waste30-clean` (10.448 ảnh), split `66e614e382c1` | Xong |
| Ablation dữ liệu (ResNet-18, 1 seed) | Xong. Chọn `full` |
| ResNet-18/34/50, 80 epoch, 3 seed | Xong |
| ResNet-50, cosine 100 epoch, weight decay 0,05, 3 seed (đối chứng khớp công thức cho kiến trúc) | **Xong**: test macro-F1 73,41 ± 0,23 |
| **ResNet-18/34/50, cosine 100 epoch, weight decay 0,1, 3 seed (baseline chính, 3 mô hình)** | **Xong** (Colab): test macro-F1 69,3 / 71,1 / 73,5 |
| Mixup/CutMix + SAM, hai đợt, trên ResNet-50, 3 seed | Xong, kết quả âm |
| Nhánh A (A1–A4, H1), 1 seed (42) | Xong. Chỉ A1 (ResNet-D) vượt +2 val (77,6 so với 75,3) |
| Nhánh B (RegNetY), C1 (InceptionNeXt-T) | Đang chạy trên Kaggle (seed 42); C2 (CvT-13) chưa chạy |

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
| 12-18 | **R18/R34 chạy cùng công thức với R50** | Để bảng baseline chung một giao thức cho cả ba mô hình |
| 12-19 | **Chốt baseline chính = bộ weight decay 0,1 (R18/R34/R50, 3 seed); R50 là baseline chính** | R18/R34 đã chạy ở 0,1 cùng R50, không chạy ở 0,05; dùng một công thức cho cả ba để tránh phải giải thích vì sao thiếu. R50 ở 0,05 và 0,1 bằng nhau trong nhiễu |
| 12-19 | Phân tích lỗi: nhãn nhiễu giải thích ≤2,5 điểm, không có lệch miền train–test; điểm lớp tương quan với số ảnh core | Chỉ cần dự đoán có sẵn, xem `error-analysis.md` |
| 12-20..23 | **Chuyển sang bài toán 15 nhãn (`waste30-v2r3w`); chốt SE-ResNeXt-50-D** | Hơn baseline ResNet-50 khoảng 3,6 điểm test macro-F1 ở cả 3 seed, ít tham số hơn SE-ResNet-50-D; các biến thể khác không hơn hoặc chỉ 1 seed |

## Lưu ý khi đọc kết quả
- Hai kernel Kaggle từng bị chết sau khoảng 5 giờ (`Kernel died`, không có lỗi Python). Từ đó mỗi kernel nên chạy dưới khoảng 4,5 giờ phiên; các seed 777 của Mixup/CutMix + SAM và hai đợt được chạy lại riêng. Trong `results/upgrade-resnet50/*-seed42-123/` còn history dở dang của seed 777; dùng thư mục `*-seed777`.
- Mọi hệ số tốc độ của mô hình mới trong tài liệu nghiên cứu là ước lượng, ngoại trừ các số đo ghi rõ trên RTX 3050.

## Việc tiếp theo
1. (Xong) Bảng baseline ba mô hình, weight decay 0,1. Việc chưa làm: R18/R34 ở weight decay 0,05 (tuỳ chọn).
2. Nhánh A: ablation trên seed 42 (ResNet-D, ECA, chính quy hoá, đầu GeM + đa tỉ lệ), rồi ghép.
3. Nhánh B: RegNetY-4.0GF, 1 seed sàng lọc.
4. Nhánh C: InceptionNeXt-T trước, CvT-13 sau (chậm hơn nhiều).
5. Ứng viên nào hơn baseline khoảng 2 điểm val trên seed 42 mới chạy seed 123 và 777; kết luận theo quy tắc trong mục 6 của hướng dẫn.
