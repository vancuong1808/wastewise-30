# Hướng tiếp theo cho phân loại rác

Ngày kiểm tra nguồn: 27/11/2026. Đây là đề xuất nghiên cứu, chưa có thực nghiệm mới trong repository.

## Đọc kết quả hiện tại

Ảnh benchmark không CutMix cho thấy ResNet50+CBAM đạt 82.80% accuracy, cao hơn ResNet50 3.26 điểm và cao hơn Res2Net50+CBAM 1.05 điểm. Trong ảnh có CutMix, thêm CutMix vào Res2Net50+CBAM chỉ tăng 0.35 điểm accuracy và 0.01 điểm macro-F1. Cấu hình đầy đủ hơn ResNet50+CBAM 0.09 điểm accuracy nhưng thấp hơn 0.27 điểm macro-F1.

Các con số này chưa hỗ trợ lợi ích của việc ghép Res2Net và CutMix. Không dùng chênh lệch giữa hai ảnh chạy khác nhau để quy đóng góp cho riêng một thành phần. Cần CSV từng seed và dự đoán từng ảnh để lượng hóa độ ổn định.

## Dataset trên 10.000 ảnh

| Dataset | Quy mô nguồn công bố | Nhãn và mức phù hợp | Nguồn |
|---|---|---|---|
| TrashBox | 17.785 ảnh, 7 lớp chính | Nhựa, giấy, bìa, kim loại, kính, rác điện tử, rác y tế. Ưu tiên nếu muốn đề tài phân loại vật liệu dễ trình bày. | [Repository tác giả](https://github.com/nikhilvenkatkumsetty/TrashBox), [paper gốc](https://www.fruct.org/files/publications/volume-31/fruct31/Kum.pdf) |
| HGI-30 | 18.000 ảnh, 30 lớp | Vật dụng và rác sinh hoạt cụ thể. Có biến đổi góc nhìn, nền và ánh sáng. | [Paper](https://www.sciopen.com/local/article_pdf/10.26599/TST.2021.9010072.pdf), [DOI dữ liệu](https://doi.org/10.5281/zenodo.4646699) |
| Garbage Classification | Khoảng 15.000 ảnh, 12 lớp | Dễ gắn vào Kaggle, có quần áo và giày. Lệch lớp nên cần macro-F1. | [Kaggle tác giả](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) |
| MWCD v1 | 35.168 ảnh, 9 lớp | Bộ gộp nhiều nguồn, phù hợp thử khả năng tổng quát nhưng cần kiểm tra trùng lặp theo nguồn. | [Mendeley Data](https://data.mendeley.com/datasets/x863v66fv3/1) |

TrashBox có mâu thuẫn thống kê. README ghi 17.785 nhưng tổng số theo lớp ghi trong README là 17.785; một nghiên cứu sau sử dụng 17.853. Cần đếm archive thực tải và ghi manifest. Repository có liên kết riêng cho validation/test, cần lấy đủ thay vì chỉ tải thư mục training.

Kaggle Garbage Classification ghi 15.150 trong mô tả, trong khi nghiên cứu sau ghi 15.515. Chốt số lượng sau kiểm tra file. HGI-30 có nguồn tải DOI nhưng trình duyệt nghiên cứu chưa mở được trang Zenodo, chưa xác minh tải archive thành công.

MWCD gộp TrashNet, Garbage Classification, GD và RealWaste. Nếu dùng MWCD để train, không dùng các bộ thành phần làm external test trước khi loại giao nhau. Nguồn công bố của MWCD mô tả chuẩn hóa nhãn và lọc trùng, vẫn cần kiểm tra độc lập.

## Các pipeline có bằng chứng đáng xem

### 1. ResNet50 cải tiến downsampling và fusion đa tầng

[Ma, Li, Zhang, 2022 — An Improved ResNet-50 for Garbage Image Classification](https://hrcak.srce.hr/en/281668).

Paper báo cáo trên TrashNet: ResNet50 84.46%; thêm attention và sửa downsampling 88.40%; thêm fusion đa tỉ lệ ngang/dọc 92.08%. Mức tăng tổng là 7.62 điểm. Hướng này tái sử dụng thông tin ở nhiều tầng thay vì chỉ thêm attention cuối nhánh. Trang tóm tắt xác nhận kết quả, PDF bị lỗi truy cập trong lần kiểm tra này nên cần đọc đủ chi tiết trước khi triển khai tái lập.

### 2. Weighted fusion + depthwise separable convolution + weighted focal loss

[Li và cộng sự, PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0317999).

Báo cáo 84.52% → 94.13%, tăng 9.61 điểm trên TrashNet. Có stem đa nhánh 3/5/7, fusion có trọng số, convolution tách kênh, focal loss có trọng số. Train 250 epoch, 224px, không pretrain. Điểm yếu là split train/validation 8:2 nhưng mô tả đánh giá gọi test; lấy trung bình 10 epoch cuối. Thiếu ablation đầy đủ cho từng thành phần. Đây là giả thuyết cần tái lập bằng test riêng.

### 3. Transfer learning và ensemble

[Deep Ensemble Learning Model for Waste Classification Systems](https://www.mdpi.com/2071-1050/18/1/24), Table 11, báo cáo trên TrashBox: ResNet50 85.9%, ConvNeXtLarge 94.9%, ensemble có trọng số 95.8%. Tăng 9.9 điểm so với ResNet50 nhưng chỉ 0.9 điểm so với single model mạnh nhất. Dùng pretrained và ba mô hình, chi phí lớn hơn; không quy toàn bộ mức tăng cho một block attention tự thiết kế.

## Đề xuất thực nghiệm

Ưu tiên TrashBox vì gần 18k ảnh và bảy lớp chính. HGI-30 là lựa chọn thứ hai nếu muốn phân biệt vật thể cụ thể. Chưa tải hay thay đổi dữ liệu hiện có.

Pipeline đề xuất để kiểm chứng: ảnh → ResNet50 → lấy feature ở stage 2/3/4 → chiếu mỗi stage về cùng số kênh bằng conv 1×1 → global pooling → fusion có trọng số học được → classifier. Có thể thêm CBAM sau khi kiểm chứng fusion. Đây là thiết kế đề xuất lấy cảm hứng từ feature fusion, không phải bản sao chính xác của hai paper trên.

Ablation tối thiểu: ResNet50; ResNet50+CBAM; ResNet50+fusion; ResNet50+fusion+CBAM. Sau đó mới thử weighted CE/focal loss trên cấu hình tốt nhất. Chạy cùng split, cùng ngân sách tìm hyperparameter, ba seed. Giữ nhóm ảnh gần trùng/cùng vật thể trong một split. Chỉ augmentation và oversampling train. Nếu dataset có split chính thức, kiểm tra và giữ split đó.

Tách benchmark random initialization và pretrained. Không dùng pretrained cho riêng mô hình đề xuất. Báo cáo accuracy, macro-F1, recall từng lớp, số tham số, latency, thời gian train, mean/std và delta ghép cặp theo seed; dùng paired bootstrap trên dự đoán cùng test. Với ba seed, kết luận về độ ổn định vẫn còn hạn chế.

Mức tăng 3–5 điểm macro-F1 có thể đặt làm mục tiêu nghiên cứu trước thí nghiệm. Không xem đó là mức tăng bảo đảm. Dữ liệu nhiều hơn giúp đo đáng tin hơn nhưng không bảo đảm khoảng cách với ResNet lớn hơn.
