# WasteWise-30: hướng dẫn toàn bộ dự án cho người mới

Tài liệu này giải thích **dự án làm gì, mô hình baseline là gì, từng thuật ngữ nghĩa là gì, từng giai đoạn thử nghiệm cho kết quả ra sao và vì sao đi đến lựa chọn hiện tại**. Người mới đọc từ trên xuống dưới là hiểu được luồng. Số liệu chi tiết và bảng đầy đủ nằm ở [`results.md`](results.md); trạng thái công việc nằm ở [`progress.md`](progress.md).

Quy ước: mọi con số là phần trăm (%) nếu không ghi khác. "Seed" là số khởi tạo ngẫu nhiên, dự án luôn chạy 3 seed (42, 123, 777) và báo trung bình.

---

## 1. Bài toán

Cho một tấm ảnh một món đồ rác gia dụng (chai nhựa, lon, hộp bìa, quần áo...), mô hình phải nói **nó thuộc 1 trong 30 loại**. Đây là bài toán **phân loại ảnh 30 lớp**.

Mục tiêu của dự án có hai phần:
1. Làm một **bộ dữ liệu 30 lớp sạch** (loại ảnh trùng, ảnh gán sai nhãn, ảnh không có đồ vật).
2. Xây **một mô hình ResNet tự viết từ đầu** (không dùng trọng số có sẵn), đặt ra một baseline thật chắc, rồi làm một **phiên bản cải tiến** thắng baseline một cách rõ ràng, có kiểm chứng thống kê.

"Tự viết từ đầu" ở đây nghĩa là: từng khối ResNet được viết bằng PyTorch trong dự án và **khởi tạo ngẫu nhiên**, không tải mô hình đã học sẵn trên ImageNet (gọi là *pretrained*).

## 2. Dữ liệu và cách chia

| Nhóm ảnh | Số lượng | Dùng để |
|---|---:|---|
| **core** (bộ gốc 30 lớp đã làm sạch: thư mục `default` + `real_world`) | 7.966 | train, val, test |
| **external** (ảnh thêm từ nguồn ngoài) | 2.116 | chỉ train |
| **stylized** (hình vẽ rõ ràng, render, mẫu báo) | 153 | chỉ train |
| **worn** (quần áo đã cắt gọn, bỏ mặt người) | 181 | chỉ train |
| **restored** (giá treo quần áo, đống quần áo) | 32 | chỉ train |

- Tổng sau làm sạch: 10.448 ảnh. Từ 15.000 ảnh thô, 4.668 ảnh trùng bị bỏ, 748 ảnh nằm ở hai thư mục lớp khác nhau (nhãn mâu thuẫn), và còn nhiều nhóm khác (ngoài chủ đề, đồ hoạ, nhãn sai). Quy tắc soát tay: [`review-rules.md`](review-rules.md).
- **Chia 70 / 15 / 15** trên ảnh core: **train 8.071**, **val 1.193**, **test 1.181**. Ảnh bổ sung chỉ vào train. Lý do: val và test phải là ảnh "sạch" để điểm đáng tin.
- **Cố định bằng dấu vân tay** (`66e614e382c1`): một chuỗi băm của danh sách val/test. Mọi lần train đều in dấu này; nếu khác nghĩa là chia khác, kết quả không so sánh được.
- Ảnh trùng hoặc gần trùng được gom theo nhóm, nên **không có ảnh cùng nhóm nằm ở cả train lẫn test** (nếu có, mô hình "ăn gian" học thuộc).
- Mỗi ảnh còn có **domain**: `default` (ảnh gọn, nền sạch) và `real_world` (ảnh đời thực, nền lộn xộn). Điểm `real_world` luôn thấp hơn `default` vài điểm, vì khó hơn.

Biểu đồ về dữ liệu (tạo từ pipeline làm sạch): `data/final/waste30-clean/report/` (không nằm trong git); ảnh mẫu và ảnh tăng cường: [`results/shared/data-samples.png`](../results/shared/data-samples.png), [`augmentation-preview.png`](../results/shared/augmentation-preview.png).

## 3. Thuật ngữ cần biết (giải thích bằng ví dụ đời thường)

**Về dữ liệu và đánh giá**
- **Train / val / test**: giống ôn thi. *Train* là sách bài tập (học trực tiếp), *val* là đề thi thử (dùng để chọn cách học, chọn thời điểm dừng), *test* là đề thi thật (chỉ xem một lần để báo cáo). Dự án **chọn mọi thứ theo val, test chỉ báo cáo**.
- **Accuracy (độ chính xác)**: tỉ lệ ảnh đoán đúng.
- **Macro-F1**: trung bình điểm F1 của từng lớp, **mỗi lớp nặng như nhau**. F1 của một lớp kết hợp "đoán đúng bao nhiêu trong số ảnh nó đoán là lớp đó" (precision) và "tìm được bao nhiêu trong số ảnh thật của lớp đó" (recall). Dùng macro-F1 vì lớp nhỏ không bị lấn át; đây là điểm chính của dự án.
- **Overfit (học vẹt)**: điểm train rất cao (~99%) mà val/test thấp hơn nhiều (~75%): mô hình thuộc lòng ảnh train thay vì hiểu quy luật. Khoảng cách này là vấn đề lớn nhất ở đây.
- **Seed**: số mồi cho ngẫu nhiên (khởi tạo trọng số, thứ tự ảnh, tăng cường). Cùng cấu hình, khác seed cho kết quả lệch nhau khoảng ±0,5–1 điểm. Vì thế phải chạy 3 seed.
- **McNemar**: phép kiểm định thống kê so sánh hai mô hình trên **cùng một tập ảnh test**: xem số ảnh A đúng mà B sai so với B đúng mà A sai, để biết hơn kém có phải do may rủi không.
- **Ablation**: bỏ hoặc thêm từng thành phần một để xem thành phần nào thật sự có ích.

**Về mô hình**
- **ResNet**: mạng nơ-ron tích chập sâu có **kết nối tắt** (residual connection): mỗi khối học "phần cần sửa thêm" rồi cộng với đầu vào, nên mạng sâu vẫn học được. Gồm các tầng **tích chập** (quét bộ lọc nhỏ trên ảnh để tìm cạnh, góc, hoa văn).
- **BasicBlock / Bottleneck**: hai kiểu khối. BasicBlock (ResNet-18/34) gồm hai conv 3×3. Bottleneck (ResNet-50) gồm conv 1×1 nén kênh, conv 3×3, conv 1×1 mở kênh: ít tính toán hơn cho cùng độ sâu.
- **ResNet-18 / 34 / 50**: ba cỡ (khoảng 11,2M / 21,3M / 23,6M tham số). "Tham số" là các con số mô hình tự điều chỉnh khi học.
- **BatchNorm**: chuẩn hoá giá trị bên trong mạng theo từng lô ảnh để học ổn định, nhanh hơn.
- **Zero-init của BN cuối mỗi khối**: ban đầu nhánh sửa đổi bằng 0, khối chạy như phép "chép nguyên đầu vào", giúp huấn luyện êm lúc đầu.
- **GAP (Global Average Pooling)**: gộp bản đồ đặc trưng cuối thành một vector bằng cách lấy trung bình mọi vị trí.

**Về cách huấn luyện**
- **Epoch**: một lượt học hết toàn bộ ảnh train. **Batch**: nhóm ảnh học cùng lúc (ở đây 128).
- **Loss (hàm mất mát)**: số đo "đoán sai bao nhiêu"; học là làm nó giảm. Dùng **cross-entropy** (phạt nặng khi tự tin mà sai).
- **Label smoothing 0,1**: nhãn đúng được coi là "90%" thay vì 100%, để mô hình đỡ tự tin quá mức.
- **Class weight**: lớp ít ảnh được tính nặng hơn một chút trong loss.
- **AdamW**: thuật toán cập nhật trọng số. **Learning rate (LR, 1e-3)**: bước đi mỗi lần cập nhật. **Weight decay (0,05)**: kéo trọng số nhẹ về 0 để chống học vẹt.
- **Warmup**: 5 epoch đầu tăng LR dần từ nhỏ lên, tránh sốc lúc đầu. **Cosine**: sau đó LR giảm dần theo đường cong cosin về gần 0, giúp mô hình "lắng" vào một nghiệm tốt cuối quá trình.
- **EMA (trung bình động mũ)**: giữ một bản trọng số "mượt" là trung bình các bản gần đây (hệ số 0,998). Bản EMA thường tổng quát hoá tốt hơn bản thô. Điểm báo cáo là của bản EMA.
- **AMP (mixed precision)**: tính bằng số nửa độ chính xác để nhanh hơn, tốn ít bộ nhớ.
- **Data augmentation (tăng cường dữ liệu)**: biến đổi ảnh khi học (cắt ngẫu nhiên, lật, đổi màu TrivialAugment, che ngẫu nhiên RandomErasing) để mô hình thấy "nhiều" ảnh hơn.
- **Early stopping**: dừng nếu val không tốt hơn sau một số epoch (dự án dùng 20; ở 100 epoch cuối tắt đi).

**Về các kỹ thuật đã thử**
- **Mixup / CutMix**: trộn hai ảnh (cộng mờ, hoặc cắt dán một mảng) và trộn luôn nhãn ("60% chai, 40% lon"): *nhãn mềm*.
- **SAM**: tìm nghiệm "phẳng" (xung quanh nghiệm, loss ít tăng) vì nghiệm phẳng thường tổng quát hoá tốt hơn. Tốn gấp đôi thời gian mỗi bước.
- **Hai đợt / one-cycle / warm restart**: học một đợt ngắn, rồi nạp lại mô hình tốt nhất và học tiếp với LR tăng rồi giảm.
- **Flatness probe (đo độ phẳng)**: cộng nhiễu ngẫu nhiên vào trọng số với độ lớn tăng dần rồi xem loss tăng nhanh cỡ nào.
- **ResNet-D, ECA, GeM, DropPath...**: các cải tiến kiến trúc, xem mục 8.

## 4. Mô hình baseline

> **Baseline chính để so sánh mọi cải tiến: ResNet-50, cosine 100 epoch, 3 seed, test macro-F1 73,41 ± 0,23.** Bản 80 epoch chỉ để chọn mô hình và tham chiếu.

Baseline là **ResNet-50 tự viết, train từ đầu, cosine 100 epoch**, dùng toàn bộ nhóm dữ liệu train ("full").

| Thành phần | Giá trị |
|---|---|
| Mô hình | ResNet-50: 23,6M tham số, khởi tạo kaiming, zero-init BN cuối khối |
| Tối ưu | AdamW, LR 1e-3, weight decay 0,05 (không áp cho BN và bias) |
| Lịch LR | Warmup 5 epoch rồi cosine, tổng 100 epoch |
| Loss | Cross-entropy, label smoothing 0,1, class weight tỉ lệ 1/√n |
| Tăng cường | RandomResizedCrop 224 (0,6–1), lật ngang, TrivialAugmentWide, RandomErasing 0,15 |
| Khác | Batch 128, EMA 0,998, AMP; **không** Mixup/CutMix/SAM |
| Chọn epoch | Epoch có val macro-F1 cao nhất (bản EMA) |

**Kết quả baseline (3 seed)**

| Seed | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| 42 | 75,3 | 75,3 | 73,7 |
| 123 | 74,4 | 75,0 | 73,2 |
| 777 | 75,1 | 74,9 | 73,4 |
| **Trung bình** | **~74,9** | **~75,1** | **73,41 ± 0,23** |

Train accuracy khoảng 98,8% nên mô hình học vẹt khá nhiều (khoảng cách ~24 điểm giữa train và test).

Hình đọc cùng bảng: [`learning-curves.png`](../results/upgrade-resnet50/cosine100-seed42-123/learning-curves.png) (loss, accuracy, macro-F1 của train/val/test theo epoch), [`confusion-matrix.png`](../results/upgrade-resnet50/cosine100-seed42-123/confusion-matrix.png) (ô hàng i cột j là số ảnh lớp i bị đoán thành lớp j), [`class-f1.png`](../results/upgrade-resnet50/cosine100-seed42-123/class-f1.png) (điểm từng lớp).

**Cách đọc đường cong học:** đường train đi lên gần 100%, đường val và test dừng ở ~75% và nằm sát nhau (chứng tỏ val và test cùng độ khó, chia hợp lý). Loss val chạm đáy quanh epoch 60–75 rồi đi ngang; khoảng cách giữa train loss và val loss chính là học vẹt.

## 5. Các giai đoạn đã làm và bài học

Mỗi giai đoạn trả lời một câu hỏi, và quyết định của giai đoạn sau dựa vào giai đoạn trước.

### Giai đoạn 1. Nên dùng nhóm dữ liệu nào? (ablation dữ liệu, ResNet-18, 80 epoch, 1 seed)
| Dữ liệu train | Val macro-F1 | Test acc |
|---|---:|---:|
| Chỉ core | 67,1 | 68,2 |
| + external | 69,2 | 69,9 |
| + stylized | 69,2 | 70,1 |
| + worn + restored (full) | 69,3–69,4 | 70,4 |

**Kết luận:** ảnh ngoài giúp khoảng 2 điểm; các nhóm nhỏ còn lại nằm trong nhiễu. Chọn "full". (Chỉ 1 seed.)

### Giai đoạn 2. Đã học đủ chưa? (20 epoch so với 80 epoch)
Ở **20 epoch** mô hình chưa hội tụ: train acc chỉ ~56–60%, val macro-F1 45,7–50,1, epoch tốt nhất luôn là 19 hoặc 20. **Kết luận:** bỏ ngân sách 20 epoch (giữ làm tham khảo ở [`results.md`](results.md)).

### Giai đoạn 3. Mô hình lớn hơn có tốt hơn không? (ResNet-18/34/50, 80 epoch, 3 seed)
| | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---:|---:|---:|
| Val macro-F1 | 69,5 | 69,9 | **73,0** |
| Test macro-F1 | 69,0 | 69,5 | **71,9** |
| Tham số | 11,2M | 21,3M | 23,6M |

Kiểm định McNemar: ResNet-50 hơn ResNet-18 và ResNet-34 ở hầu hết seed (p từ 0,0003 đến 0,16). ResNet-18 và 34 không khác nhau đáng kể. **Kết luận:** chọn ResNet-50 làm mô hình để cải tiến.

Biểu đồ so sánh ba mô hình: [`results/benchmark-80ep/merged/overview.png`](../results/benchmark-80ep/merged/overview.png).

### Giai đoạn 4. Vấn đề nằm ở mô hình hay ở dữ liệu?
Ba nhận xét từ kết quả (suy luận, chưa kiểm chứng trực tiếp):
- Mọi mô hình đều đạt 97–98% trên train: **sức chứa (capacity) không phải nút thắt**. Tăng gấp đôi tham số chỉ thêm ~3 điểm.
- Điểm từng lớp tương quan với số ảnh core của lớp (r ≈ 0,56) mà **không** tương quan với tổng ảnh train (r ≈ −0,05).
- 56% ảnh test đúng ở cả 9 lần chạy, 15% sai ở cả 9: lỗi mang tính hệ thống (các cặp gần giống như hộp bìa ↔ bao bì bìa, nắp cốc ↔ hộp nhựa, lon thép ↔ lon nhôm).

**Kết luận:** chủ yếu là **thiếu dữ liệu** để học từ đầu; kiến trúc cải tiến là hướng đáng thử nhưng đừng kỳ vọng nhảy vọt.

### Giai đoạn 5. Học lâu hơn: 80 → 100 epoch
Cùng công thức, thêm 20 epoch cho **+2 điểm** (val 73,0 → 74,9; test macro-F1 71,9 → 73,4). Đường val vẫn nhích lên nhẹ đến gần cuối, nên 80 epoch còn hơi ngắn. **Kết luận:** baseline cuối là **cosine 100 epoch**.

### Giai đoạn 6. Các cách huấn luyện nâng cao có giúp không? (ResNet-50, 3 seed mỗi cách)
| Cách huấn luyện | Val macro-F1 | Test macro-F1 |
|---|---:|---:|
| **Cosine 100 epoch (baseline)** | **~74,9** | **73,4** |
| Mixup/CutMix + SAM ở 20 epoch cuối, 100 epoch | ~73,5 | 72,9 |
| Hai đợt: 20 epoch (SAM, EMA), rồi 60 epoch one-cycle, LR đỉnh 3e-4 | ~67,1 | 66,7 |

Hình: [`results/upgrade-resnet50/recipes-val-curves.png`](../results/upgrade-resnet50/recipes-val-curves.png) (val macro-F1 và val loss theo epoch, trung bình 3 seed).

- **Mixup/CutMix + SAM:** train acc giảm (96 so với 99), nhưng điểm test không tăng; thấp hơn baseline cùng số epoch. Bài gốc mixup chỉ thấy lợi khi huấn luyện dài hơn nhiều (ImageNet: không khác ở 90 epoch, có lợi ở 200 epoch).
- **Hai đợt, diễn ra đúng như sau** (tổng 80 epoch, ResNet-50):
  1. **Đợt 1 = 20 epoch** (epoch 1–20): AdamW LR 1e-3, warmup 5 epoch rồi cosine về 0 ở epoch 20, SAM bật mọi bước, EMA 0,998.
  2. **Lấy checkpoint tốt nhất của đợt 1** theo val macro-F1 (bản EMA). Cả 3 seed đều là **epoch 20** (epoch cuối của đợt 1), vì val F1 còn tăng ở mọi epoch, nghĩa là mô hình chưa hội tụ. Điểm lấy ra: val F1 47,6 / 48,6 / 48,0 (seed 42 / 123 / 777).
  3. **Đợt 2 = 60 epoch** (epoch 21–80): nạp đúng trọng số EMA epoch 20 đó, tạo AdamW mới, EMA mới và bộ chia tỉ lệ mới (trạng thái optimizer của đợt 1 không được lưu trong checkpoint), tắt SAM. LR theo one-cycle: 3,2e-5 ở epoch 21, tăng đến đỉnh **3e-4 ở epoch 38**, rồi cosine giảm về 3e-7 ở epoch 80. Checkpoint cuối là epoch có val F1 cao nhất trong cả 80 epoch: **epoch 78 / 76 / 76**, đều nằm ở đợt 2, với val F1 67,1 / 68,0 / 66,4.
  - Vì đợt 1 chỉ đưa mô hình tới ~48 val F1, đợt 2 gần như học lại từ đầu với LR đỉnh thấp hơn baseline (3e-4 so với 1e-3), và val F1 vẫn còn tăng ở epoch 80.
  - Lần thử đầu (chỉ seed 42): công cụ dò LR (2 epoch, 1e-6 → 1e-2, chạy trên mô hình epoch 20) chọn LR đỉnh 1e-4, đúng mức sàn cho phép; đợt 1 giống hệt (tốt nhất epoch 20, val F1 47,4), kết quả cuối chỉ 60,6 ở epoch 71. Thua baseline khoảng 7–8 điểm val và 6–7 điểm test macro-F1, ở cả 3 seed. Một lần thử đầu với LR do công cụ dò LR chọn (1e-4) còn tệ hơn (val 60,6); công cụ dò chạy trên mô hình chưa hội tụ nên chọn sai.
- **Đo độ phẳng** ba mô hình ResNet-50 80 epoch ([`results/flatness-resnet50/flatness.png`](../results/flatness-resnet50/flatness.png)): seed 123 "sắc" nhất nhưng điểm không tệ, nên với 3 điểm dữ liệu độ sắc không dự báo được kết quả.

**Kết luận:** giữ nguyên công thức baseline. Hai cách này **không** cải thiện nên chỉ ghi là kết quả âm.

### Quyết định về phạm vi thử nghiệm (ghi lại để người sau khỏi chạy lại)
Hai cách huấn luyện mới (Mixup/CutMix + SAM, hai đợt) chỉ được chạy **trên ResNet-50** (đủ 3 seed), **không** chạy trên ResNet-18/34. Lý do: ResNet-50 là mô hình tốt nhất ở giai đoạn 3 và là mô hình sẽ được cải tiến; hai cách đó đã không thắng ở ResNet-50, nên chạy lại ở hai mô hình nhỏ hơn không đổi quyết định nào và tốn nhiều giờ GPU. Còn **ResNet-18/34 được chạy với đúng công thức baseline (cosine 100 epoch, 3 seed)** để bảng baseline cuối cùng cùng một giao thức cho cả ba mô hình (tình trạng: xem [`progress.md`](progress.md)).

## 6. Cách so sánh công bằng (áp dụng cho mọi cải tiến)
- Cùng dữ liệu, cùng dấu vân tay chia, cùng công thức (100 epoch cosine), **cùng 3 seed**; chỉ thay đúng một thứ.
- **Chọn mô hình và epoch theo val**, test chỉ xem để báo cáo.
- Gọi là **cải tiến thật** khi: val macro-F1 trung bình hơn baseline khoảng **+2 điểm** và **thắng ở cả 3 seed**. Báo cáo kèm chênh lệch trung bình ± độ lệch, kích thước hiệu ứng, và McNemar trên test.
- Lý do cần khắt khe: chỉ riêng đổi seed đã làm kết quả lệch ±0,5–1 điểm.

## 7. Cải tiến đang chuẩn bị (ba nhánh)

Nghiên cứu: [`research-notes/architecture-improvements.md`](research-notes/architecture-improvements.md), [`-2.md`](research-notes/architecture-improvements-2.md), [`-3.md`](research-notes/architecture-improvements-3.md), [`regnety-spec.md`](research-notes/regnety-spec.md). Mỗi file có phần "Kiểm tra độc lập" cuối bài ghi con số nào đã đối chiếu với bài gốc và con số nào chỉ là ước lượng.

| Nhánh | Ý tưởng | Thay đổi | Kernel |
|---|---|---|---|
| **A** ResNet-50 cải tiến | Giữ chi tiết mịn và tổng hợp đặc trưng tốt hơn | ResNet-D (stem 3 conv, shortcut có AvgPool), ECA (chú ý kênh nhẹ), đầu GeM + đặc trưng stage 3, Dropout | a1-d, a2-eca, a3-regularizers, h1-head, a4-full-head |
| **B** Họ CNN khác | RegNetY-4.0GF | Kiến trúc tìm bằng quy luật thiết kế mạng, có SE | b-regnety4gf |
| **C** Họ hiện đại | InceptionNeXt-T, CvT-13 | Conv hiện đại / lai conv và attention | c1-inceptionnext, c2-cvt13 |

Mọi mô hình được viết tay trong `training/arch/` và kiểm bằng `training/test_arch.py` (số tham số khớp bản `timm` với RegNetY và InceptionNeXt). Ablation tách từng thay đổi trên seed 42 trước, rồi chỉ ứng viên tốt nhất mới chạy thêm seed 123 và 777.

## 8. Giải thích các cải tiến kiến trúc

- **ResNet-D / ResNet-C**: bỏ conv 7×7 ở đầu thay bằng ba conv 3×3, và ở nhánh tắt dùng AvgPool rồi mới conv 1×1, để không "bỏ qua" 3/4 vị trí khi thu nhỏ ảnh. Giữ được cạnh mảnh, hoa văn bề mặt.
- **ECA**: mỗi kênh đặc trưng được nhân một hệ số 0–1 học được (kênh nào quan trọng thì giữ), tính rẻ bằng một conv 1 chiều; chỉ thêm khoảng 80 tham số.
- **GeM**: thay phép lấy trung bình đều bằng phép lấy trung bình có luỹ thừa p học được (p=1 là trung bình, p lớn tiến tới lấy giá trị lớn nhất), nên tập trung vào vùng nổi bật thay vì nền.
- **Đặc trưng đa tỉ lệ**: nối thêm đặc trưng của stage 3 (chi tiết mịn hơn) vào đặc trưng stage 4 (ngữ nghĩa cao hơn) trước lớp phân loại.
- **DropPath (stochastic depth)**: ngẫu nhiên bỏ cả một khối trong lúc học để chống học vẹt. Nghiên cứu cho thấy ở lịch 100 epoch nó có thể có hại, nên chỉ thử riêng với giá trị nhỏ.
- **RegNetY**: họ ResNet-có-cấu-trúc-đều với khối chú ý SE; ở bài gốc hơn ResNet-50 khoảng 2,6 điểm trên ImageNet cùng lịch 100 epoch.
- **InceptionNeXt / CvT**: conv hiện đại tách thành nhánh dải ngang/dọc; hoặc transformer với conv ở khâu tạo token. Bằng chứng trên tập nhỏ chỉ là gián tiếp.

## 9. Bản đồ file

| Cần tìm | Ở đâu |
|---|---|
| Số liệu chi tiết, protocol, McNemar | [`results.md`](results.md) |
| Trạng thái, việc đang chờ, quyết định | [`progress.md`](progress.md) |
| Kết quả từng lần chạy (CSV, ảnh, log) | `results/benchmark-80ep/`, `results/upgrade-resnet50/`, `results/ablation-80ep/`, `results/flatness-resnet50/` |
| Code mô hình | `training/arch/` |
| Sinh notebook Kaggle | `training/make_clean_notebook.py`, `training/make_kernels.py` |
| Gộp kết quả 3 seed | `training/merge_benchmark.py` |
| Đo độ phẳng | `training/probe_flatness.py` |
| Checkpoint `.pt` | Không có trong git (ổ E của máy huấn luyện, và trên Kaggle) |
