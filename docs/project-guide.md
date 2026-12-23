# WasteWise-30: hướng dẫn toàn bộ dự án cho người mới

Tài liệu này giải thích **dự án làm gì, mô hình baseline là gì, từng thuật ngữ nghĩa là gì, từng giai đoạn thử nghiệm cho kết quả ra sao và vì sao đi đến lựa chọn hiện tại**. Người mới đọc từ trên xuống dưới là hiểu được luồng. Số liệu chi tiết và bảng đầy đủ nằm ở [`results.md`](results.md); trạng thái công việc nằm ở [`progress.md`](progress.md).

Quy ước: mọi con số là phần trăm (%) nếu không ghi khác. "Seed" là số khởi tạo ngẫu nhiên, dự án luôn chạy 3 seed (42, 123, 777) và báo trung bình.

## Tóm tắt trong một phút

- **Bài toán:** nhận ảnh một món rác gia dụng, đoán thuộc 1 trong 30 loại. Dữ liệu: 10.448 ảnh đã làm sạch; val và test (1.193 và 1.181 ảnh) chỉ chứa ảnh gốc "core", ảnh bổ sung chỉ nằm trong train.
- **Mô hình:** ResNet viết tay, học từ đầu (không dùng trọng số có sẵn). Ba cỡ: ResNet-18, 34, 50.
- **Baseline đã chốt:** cả ba mô hình train cùng công thức (AdamW, weight decay 0,1, cosine 100 epoch, 3 seed 42/123/777). **Baseline chính để so sánh mọi cải tiến là ResNet-50: test macro-F1 73,5 ± 0,6** (R18: 69,3, R34: 71,1).
- **Vấn đề chính:** học vẹt. Train accuracy ~99% nhưng val/test chỉ ~75%. Các cách chống học vẹt đã thử (weight decay lớn hơn, Dropout/DropPath, Mixup/CutMix + SAM, hai đợt) đều không giúp; phân tích lỗi cho thấy nguyên nhân chính là thiếu ảnh cùng phân phối với test, không phải nhãn nhiễu hay lệch miền.
- **Cải tiến kiến trúc đang thử:** mới có ResNet-D (A1) cho cải thiện rõ trên 1 seed (+2,3 val); các kiến trúc khác đang chạy. Mục 5 kể từng giai đoạn, mục 7 là kết quả cải tiến.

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
- **Early stopping (dừng sớm) và patience (độ kiên nhẫn)**: nếu val macro-F1 không lập kỷ lục mới sau `patience` epoch liên tiếp thì dừng. Bộ baseline dùng patience 20; với ResNet-50 điều này chỉ kích hoạt sau epoch tốt nhất (ví dụ dừng ở epoch 93 khi epoch tốt nhất là 73), nên không đổi kết quả, chỉ tiết kiệm thời gian.
- **Weight decay (phạt trọng số)**: mỗi bước, mọi trọng số bị kéo nhẹ về 0 một lượng tỉ lệ với hệ số này (0,05 hoặc 0,1). Trọng số nhỏ thì mô hình "mượt" hơn, ít uốn theo từng ảnh train. Không áp cho BatchNorm và bias.
- **Số tham số**: tổng số con số mô hình tự điều chỉnh khi học (ví dụ ResNet-50: 23,6 triệu).
- **Checkpoint**: file `.pt` lưu trọng số của mô hình tại epoch tốt nhất, để dùng lại mà không phải train lại.
- **Macro-F1 theo miền**: tính macro-F1 riêng cho ảnh `default` và `real_world`.
- **Tương quan (r)**: số từ −1 đến 1 đo hai đại lượng đi cùng nhau đến mức nào (không chứng minh nguyên nhân).

**Về các kỹ thuật đã thử**
- **Mixup / CutMix**: trộn hai ảnh (cộng mờ, hoặc cắt dán một mảng) và trộn luôn nhãn ("60% chai, 40% lon"): *nhãn mềm*.
- **SAM**: tìm nghiệm "phẳng" (xung quanh nghiệm, loss ít tăng) vì nghiệm phẳng thường tổng quát hoá tốt hơn. Tốn gấp đôi thời gian mỗi bước.
- **Hai đợt / one-cycle / warm restart**: học một đợt ngắn, rồi nạp lại mô hình tốt nhất và học tiếp với LR tăng rồi giảm.
- **Flatness probe (đo độ phẳng)**: cộng nhiễu ngẫu nhiên vào trọng số với độ lớn tăng dần rồi xem loss tăng nhanh cỡ nào.
- **ResNet-D, ECA, GeM, DropPath...**: các cải tiến kiến trúc, xem mục 8.

## 4. Baseline: ba mô hình cùng một công thức

> **Baseline chính để so sánh mọi cải tiến: ResNet-50, cosine 100 epoch, weight decay 0,1, 3 seed: test macro-F1 73,5 ± 0,6** (val macro-F1 75,3 ± 0,5). ResNet-18 và ResNet-34 chạy đúng cùng công thức để có bảng so sánh ba cỡ mô hình trên một giao thức duy nhất.

**Công thức train (giống nhau cho cả ba mô hình):**

| Thành phần | Giá trị |
|---|---|
| Mô hình | ResNet tự viết, khởi tạo kaiming, zero-init BN cuối khối |
| Dữ liệu train | "full": core + ảnh ngoài + ảnh vẽ/render + ảnh quần áo đã cắt + ảnh khôi phục |
| Tối ưu | AdamW, LR 1e-3, **weight decay 0,1** (không áp cho BN và bias) |
| Lịch LR | Warmup 5 epoch rồi cosine, tổng 100 epoch |
| Loss | Cross-entropy, label smoothing 0,1, class weight tỉ lệ 1/√n |
| Tăng cường | RandomResizedCrop 224 (0,6–1), lật ngang, TrivialAugmentWide, RandomErasing 0,15 |
| Khác | Batch 128, EMA 0,998, AMP, early stop patience 20; **không** Mixup/CutMix/SAM |
| Chọn epoch | Epoch có val macro-F1 cao nhất (bản EMA); test chỉ để báo cáo |

**Kết quả (trung bình ± độ lệch chuẩn của 3 seed; file ở `results/baseline-3models-wd01/`):**

| Mô hình | Số tham số | Val macro-F1 | Test accuracy | Test macro-F1 | Train accuracy |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 11,2M | 70,8 ± 1,1 | 70,8 | 69,3 ± 0,4 | 99,5 |
| ResNet-34 | 21,3M | 71,0 ± 0,4 | 72,7 | 71,1 ± 0,5 | 99,5 |
| **ResNet-50 (baseline chính)** | 23,6M | **75,3 ± 0,5** | **75,0** | **73,5 ± 0,6** | 99,1 |

Theo từng seed (42 / 123 / 777), test macro-F1: ResNet-18 69,5 / 69,5 / 68,8; ResNet-34 71,5 / 71,2 / 70,5; ResNet-50 74,2 / 73,4 / 73,0. **Thứ tự R50 > R34 > R18 đúng ở cả 3 seed.**

**Vì sao chọn ResNet-50 làm baseline chính:** nó cao nhất, hơn ResNet-34 khoảng 4 điểm val và 2,4 điểm test ở mọi seed, trong khi R18 và R34 gần nhau hơn. Cả ba đều đạt ~99% train accuracy, nên khoảng cách với val/test (~24 điểm) là học vẹt chứ không phải mô hình quá nhỏ.

**Một điều cần biết khi đọc số liệu (để không bị bất ngờ):** ngoài bộ trên, ResNet-50 còn được chạy với weight decay 0,05 (cosine 100 epoch, không early stop, 3 seed): val 74,9, test macro-F1 73,41 ± 0,23. Hai bộ khác nhau trong mức nhiễu giữa các seed (73,5 và 73,41), nên chọn 0,1 hay 0,05 không đổi kết luận. Bản 0,05 được giữ làm **đối chứng khớp công thức cho các thí nghiệm kiến trúc ở mục 7** (chúng đã chạy với 0,05), xem mục 6. ResNet-18/34 không được chạy ở 0,05 vì đã chốt dùng một công thức duy nhất 0,1 cho cả ba.

Hình đọc cùng bảng: [`learning-curves.png`](../results/baseline-3models-wd01/r50/learning-curves.png) (loss, accuracy, macro-F1 của train/val/test theo epoch), [`confusion-matrix.png`](../results/baseline-3models-wd01/r50/confusion-matrix.png) (ô hàng i cột j là số ảnh lớp i bị đoán thành lớp j), [`class-f1.png`](../results/baseline-3models-wd01/r50/class-f1.png) (điểm từng lớp); cùng bộ ba hình cho R18 và R34 nằm ở `results/baseline-3models-wd01/r18/` và `r34/`.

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

### Giai đoạn 7. Phạt trọng số mạnh hơn có giảm học vẹt không? (weight decay 0,05 → 0,1, ResNet-50)
ResNet-50 với weight decay 0,1 cho test macro-F1 73,5 ± 0,6, so với 73,41 ± 0,23 ở 0,05: **như nhau trong nhiễu**. Train accuracy vẫn ~99%. **Kết luận:** tăng weight decay không giảm học vẹt; dùng 0,1 làm công thức chuẩn cho cả ba mô hình (xem mục 4).

### Giai đoạn 8. Phân tích lỗi: nguyên nhân học vẹt nằm ở đâu? ([`error-analysis.md`](error-analysis.md))
Dùng dự đoán trên test của 3 seed baseline (chỉ phân tích, không cần train thêm):
- **Lệch miền: không có giữa train và test.** Cả hai miền `default` và `real_world` đều có trong train. Ảnh `real_world` điểm thấp hơn khoảng 7 điểm accuracy (71 so với 78–79) vì khó hơn (nền lộn xộn).
- **Nhãn nhiễu: giải thích rất ít.** Khi mô hình đoán sai thì thường không tự tin (độ tự tin trung bình 0,5). Chỉ 39 ảnh test (3,3%) bị đoán cùng một nhãn sai ở cả 3 seed với độ tự tin cao; bỏ chúng thì accuracy tăng khoảng 2,5 điểm (75,3 → 77,8), còn rất xa khoảng cách ~24 điểm.
- **Lỗi hệ thống:** 18,6% ảnh test sai ở cả 3 seed; các cặp hay nhầm là các vật liệu/đồ vật rất giống nhau (chai nước ngọt nhựa ↔ chai nước nhựa, hộp bìa ↔ bao bì bìa, lon nhôm ↔ lon thép).
- **Số ảnh core của lớp tương quan với điểm** (r = +0,61), còn ảnh ngoài thì tương quan âm (−0,43): ảnh ngoài không thay thế được ảnh cùng phân phối với test. Đây là tương quan, chưa phải thí nghiệm nhân quả.

**Kết luận:** nhiều khả năng nguyên nhân chính là thiếu ảnh cùng phân phối với test cho từng lớp. Mức val 85–90% không thể đạt chỉ bằng đổi kiến trúc hay chính quy hoá với dữ liệu hiện tại; cần thêm dữ liệu core-like hoặc đổi tiền đề (trọng số pretrained). Một lần thu thêm ảnh (`external2`, 315 ảnh) đã được thử nhưng gần như không tăng các lớp yếu ([`external-data-round2.md`](external-data-round2.md)).

### Giai đoạn 9. Thử cải tiến kiến trúc ResNet-50 (nhánh A, seed 42) — xem mục 7
Chỉ ResNet-D cho cải thiện rõ; các thành phần còn lại không giúp riêng lẻ hoặc khi ghép.

## 6. Cách so sánh công bằng (áp dụng cho mọi cải tiến)
- Cùng dữ liệu, cùng dấu vân tay chia, cùng công thức (100 epoch cosine), **cùng 3 seed**; chỉ thay đúng một thứ.
- **Chọn mô hình và epoch theo val**, test chỉ xem để báo cáo.
- Gọi là **cải tiến thật** khi: val macro-F1 trung bình hơn baseline khoảng **+2 điểm** và **thắng ở cả 3 seed**. Báo cáo kèm chênh lệch trung bình ± độ lệch, kích thước hiệu ứng, và McNemar trên test.
- **Đối chứng khớp công thức:** các thí nghiệm kiến trúc nhánh A, B, C đã chạy với weight decay 0,05 và không early stop. Chúng được so với ResNet-50 weight decay 0,05 (seed 42: val 75,3, test macro-F1 73,7; trung bình 3 seed test 73,41 ± 0,23), và so thêm với baseline chính 0,1 (seed 42: val 75,2, test 74,2). Hai đối chứng cho cùng kết luận về hướng; số "so với baseline" trong mục 7 dùng bản 0,05 khớp công thức.
- Lý do cần khắt khe: chỉ riêng đổi seed đã làm kết quả lệch ±0,5–1 điểm.

## 7. Cải tiến kiến trúc (ba nhánh) và kết quả đến nay

Nghiên cứu: [`research-notes/architecture-improvements.md`](research-notes/architecture-improvements.md), [`-2.md`](research-notes/architecture-improvements-2.md), [`-3.md`](research-notes/architecture-improvements-3.md), [`regnety-spec.md`](research-notes/regnety-spec.md). Mỗi file có phần "Kiểm tra độc lập" cuối bài ghi con số nào đã đối chiếu với bài gốc và con số nào chỉ là ước lượng.

| Nhánh | Ý tưởng | Thay đổi | Kernel |
|---|---|---|---|
| **A** ResNet-50 cải tiến | Giữ chi tiết mịn và tổng hợp đặc trưng tốt hơn | ResNet-D (stem 3 conv, shortcut có AvgPool), ECA (chú ý kênh nhẹ), đầu GeM + đặc trưng stage 3, Dropout | a1-d, a2-eca, a3-regularizers, h1-head, a4-full-head |
| **B** Họ CNN khác | RegNetY-4.0GF | Kiến trúc tìm bằng quy luật thiết kế mạng, có SE | b-regnety4gf |
| **C** Họ hiện đại | InceptionNeXt-T, CvT-13 | Conv hiện đại / lai conv và attention | c1-inceptionnext, c2-cvt13 |

Mọi mô hình được viết tay trong `training/arch/` và kiểm bằng `training/test_arch.py` (số tham số khớp bản `timm` với RegNetY và InceptionNeXt). Ablation tách từng thay đổi trên seed 42 trước, rồi chỉ ứng viên tốt nhất mới chạy thêm seed 123 và 777.

**Kết quả nhánh A, ResNet-50 một seed (42), so với ResNet-50 weight decay 0,05 cùng seed (val 75,3, test macro-F1 73,7):**

| Cấu hình | Thay đổi so với baseline | Val macro-F1 | Test accuracy | Test macro-F1 | Train acc |
|---|---|---:|---:|---:|---:|
| Baseline | không | 75,3 | 75,3 | 73,7 | 98,8 |
| **A1** | ResNet-D | **77,6** | 78,3 | **77,1** | 99,4 |
| A2 | ECA | 76,1 | 75,0 | 73,8 | 99,2 |
| A3 | Dropout + DropPath 0,05 | 75,2 | 75,2 | 74,0 | 99,2 |
| H1 | GeM + đặc trưng stage 3 | 75,0 | 76,0 | 74,4 | 99,9 |
| A4 | ResNet-D + ECA + GeM + stage 3 + Dropout | 76,1 | 78,3 | 76,8 | 100,0 |

**Đọc kết quả:** chỉ **ResNet-D (A1)** vượt ngưỡng +2 val ở seed 42 (+2,3 val, +3,4 test). Ghép nhiều thành phần (A4) không tốt hơn A1 đứng riêng và đưa train accuracy lên 100% (học vẹt hơn). Đây mới là sàng lọc một seed; theo quy tắc ở mục 6, A1 cần thêm seed 123 và 777 mới kết luận được. RegNetY-4.0GF (B) và InceptionNeXt-T (C1) đang chạy seed 42; CvT-13 (C2) chưa chạy vì ước tính ~5 giờ, quá ngưỡng an toàn của Kaggle. Kết quả từng cấu hình ở `results/arch-branches/<tên>-seed42/`.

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
| Kết quả từng lần chạy (CSV, ảnh, log) | `results/baseline-3models-wd01/` (baseline chính), `results/benchmark-80ep/`, `results/upgrade-resnet50/`, `results/arch-branches/`, `results/ablation-80ep/`, `results/flatness-resnet50/`, `results/analysis/` |
| Phân tích lỗi | [`error-analysis.md`](error-analysis.md) |
| Bộ 15 nhãn: kết quả kiến trúc chốt SE-ResNeXt-50-D | [`results-waste15-se-resnext-d.md`](results-waste15-se-resnext-d.md), `results/arch-15c-v2r3w/` |
| Giải thích kiến trúc từ ResNet-18 tới SE-ResNeXt-50-D, có trích dẫn paper | [`architecture-explained.md`](architecture-explained.md) |
| Code mô hình | `training/arch/` |
| Sinh notebook Kaggle | `training/make_clean_notebook.py`, `training/make_kernels.py` |
| Gộp kết quả 3 seed | `training/merge_benchmark.py` |
| Đo độ phẳng | `training/probe_flatness.py` |
| Checkpoint `.pt` | Không có trong git (ổ E của máy huấn luyện, và trên Kaggle) |
