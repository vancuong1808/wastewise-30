# Nghiên cứu cải tiến kiến trúc ResNet-50 cho WasteWise-30

Phạm vi: tổng hợp nguồn gốc (arXiv/CVPR/ICML/ICLR) và đối chiếu trực tiếp với code/kết quả hiện có của repo (`training/waste30-clean-resnet.ipynb`, `docs/results.md`). Mọi đánh giá áp dụng cho WasteWise-30 đều tách rõ **sự thật từ nguồn** và **suy luận**; chưa chạy training.

## 1. Điểm xuất phát từ repo (sự thật đã kiểm chứng)

Đọc cell mô hình trong `training/waste30-clean-resnet.ipynb` và `docs/results.md` cho thấy:
- **Baseline ResNet-50 (23,6M tham số, ~85 phút/80 ep, ~1,8 giờ/100 ep trên Kaggle T4) ĐÃ CÓ sẵn ResNet-B** (ResNet v1.5: đặt `stride=2` ở conv 3×3 thay vì conv 1×1 đầu) và **zero-init gamma** ở BatchNorm (BN) cuối mỗi block; **chưa có** Dropout trước lớp `fc` và vẫn dùng stem 7×7 stride-2 + shortcut 1×1 stride-2 chuẩn.
- **Nút thắt hiện tại:** ở 100 epoch (seed 42/123), train accuracy đạt **98,8%**, trong khi val macro-F1 là **75,3 / 74,4%** và test macro-F1 là **73,7 / 73,2%** (`real_world` thấp hơn `default` ~8 điểm ở mốc 80 ep: 69,3% vs 77,2%). Lỗi tập trung ở các cặp gần nhau (*cardboard packaging ↔ boxes*, *plastic cup lids ↔ food containers*, *steel ↔ aluminium cans*, *soda ↔ water bottles*).
- **Hệ quả thiết kế (suy luận):** Với chỉ 8.071 ảnh train từ đầu và train acc ~99%, cải tiến kiến trúc chỉ đáng thử nếu (i) **bảo toàn chi tiết mịn/bất biến dịch chuyển** mà không tăng mạnh tham số, hoặc (ii) **regularize cấu trúc** nhẹ nhàng mà không phá hội tụ 100 epoch (như Mixup/CutMix+SAM từng làm).

## 2. Đánh giá từng kỹ thuật kiến trúc

Các số liệu ImageNet/CIFAR dưới đây trích từ bài báo gốc và mã nguồn chính thức (`torchvision` [14], `timm` [15], repo tác giả [16–19]); **không** quy đổi trực tiếp sang macro-F1 trên WasteWise-30. *Giới hạn bằng chứng (`literature-review`):* ImageNet-1K (1,28M ảnh) khác xa quy mô 8k ảnh, còn CIFAR (32×32) dùng mạng nông/không có stem stride-4 nên chỉ là bằng chứng gián tiếp. Về mặt chủ đề, các kỹ thuật chia làm 3 trục: **(i) bảo toàn chi tiết không gian** (ResNet-D, BlurPool), **(ii) chọn lọc kênh/đa tỷ lệ** (SE, ECA, ResNeXt, Res2Net, SK-Net), và **(iii) regularization cấu trúc** (DropPath, Dropout).

### 2.1. ResNet-B, ResNet-C và ResNet-D (*Bag of Tricks*, He et al., 2019) [1]
- **(a) Cơ chế & lý do:** **ResNet-B** dời `stride=2` sang conv 3×3 (tránh mất 3/4 thông tin ở conv 1×1). **ResNet-C** thay stem conv 7×7 stride-2 bằng 3 conv 3×3 liên tiếp (3→32 s=2, 32→32 s=1, 32→64 s=1). **ResNet-D** thêm `AvgPool2d(2,2)` trước conv 1×1 stride-1 ở nhánh shortcut khi giảm kích thước. *Suy luận:* Vì baseline **đã có ResNet-B**, nâng lên ResNet-D chỉ cần thêm C + D — giữ lại cạnh/mép mảnh và kết cấu vật liệu (gân lon, viền nắp, bề mặt bìa) vốn bị mất bởi stride-2 thô.
- **(b) Bằng chứng gốc (ImageNet, Table 5 [1]):** R50 chuẩn 76,21% (25M, 3,8G FLOPs) → **R50-B** 76,66% (4,1G) → **R50-C** 76,87% (4,3G) → **R50-D** **77,16%** (+0,95% so với gốc; **+0,50%** so với R50-B, thêm ~0,2G FLOPs và ~0,02M tham số).
- **(c) Dữ liệu nhỏ:** Chưa kiểm chứng riêng trong bài báo gốc [1].
- **(d) Độ khó tự viết:** Rất thấp (~15 dòng PyTorch ở `self.stem` và `shortcut()`).
- **(e) Rủi ro:** Stem 3×3 tăng nhẹ bộ nhớ activation đầu mạng (~5–8% wall-time trên T4); lợi ích riêng lẻ có thể < +1 điểm nên cần ghép cùng regularizer.

### 2.2. SE (*Squeeze-and-Excitation*) [2] và ECA (*Efficient Channel Attention*) [3]
- **(a) Cơ chế & lý do:** **SE** (hiệu chỉnh trọng số từng kênh bằng Global Average Pooling — GAP — qua hai lớp FC nén tỉ lệ $r=16$ và sigmoid) giúp mạng nhấn mạnh kênh đặc trưng hữu ích (ví dụ ánh kim loại vs giấy). **ECA** bỏ nén chiều, thay hai lớp FC bằng một lớp `Conv1d` kích thước $k$ thích ứng ($k\in\{3,5\}$) trên vector kênh sau GAP. *Suy luận:* Trên 8k ảnh, ECA hấp dẫn hơn hẳn SE vì tránh thêm ~2,5M tham số dễ overfit.
- **(b) Bằng chứng gốc (ImageNet):**
  - SE-R50 (Table 2 [2]): top-1 error 24,80% → **23,29%** (**+1,51%**), tham số 25,6M → **28,1M**, FLOPs 3,86G → 3,87G (+0,26%).
  - ECA-R50 ([3]): top-1 **77,48%** vs R50 baseline 75,20% (**+2,28%**) và vượt SE-R50 (76,71%), chỉ thêm **~80 tham số** và **$4,7\times10^{-4}$ GFLOPs**.
- **(c) Dữ liệu nhỏ:** Bản gốc SE [2] và ECA [3] không báo cáo riêng R50 trên CIFAR (chưa kiểm chứng); SE ghép với Res2NeXt-29 trên CIFAR-100 cải thiện ~0,3–1,1% error trong [7].
- **(d) Độ khó tự viết:** Rất thấp (ECA ~12 dòng; SE ~15 dòng, gắn sau `bn3` trước phép cộng shortcut).
- **(e) Rủi ro:** SE tăng 2,5M tham số dễ overfit thêm; ECA hầu như không rủi ro về tham số nhưng thêm phép GAP + `Conv1d` ở 16 block (~3–5% thời gian train).

### 2.3. Stochastic Depth / DropPath [4]
- **(a) Cơ chế & lý do:** **Stochastic Depth** (hay *DropPath* — bỏ ngẫu nhiên nhánh residual của một block theo mẫu trong lúc train, giữ nguyên nhánh shortcut) với xác suất sống giảm tuyến tính theo độ sâu $p_l = 1 - \frac{l}{L}(1 - p_L)$. *Suy luận:* Trực tiếp chống overfit (train 99%) bằng cách ép các block sâu không phụ thuộc cứng vào nhau, hoạt động như ensemble ngầm nhiều độ sâu mà không làm nhiễu nhãn như Mixup/CutMix.
- **(b) Bằng chứng gốc:** Không tăng tham số/FLOPs, thậm chí giảm 20–40% thời gian train ở thiết lập gốc [4]; dùng làm regularizer chủ lực trong ResNet-RS [11] và ResNet Strikes Back [12] (A2 dùng `drop_path_rate=0,05`).
- **(c) Dữ liệu nhỏ (bằng chứng mạnh [4]):** Trên **CIFAR-10**, ResNet-110 giảm test error từ 6,41% → **5,25%** (-1,16%); trên **CIFAR-100**, giảm từ 27,76% → **24,98%** (-2,78%).
- **(d) Độ khó tự viết:** Rất thấp (~10 dòng cho hàm `drop_path` theo sample-wise broadcast + linear schedule qua 16 block).
- **(e) Rủi ro:** Tỷ lệ bỏ quá lớn (`>0,15`) trên lịch 100 epoch ngắn dễ gây underfit; cần giữ nhẹ (`0,05–0,10`).

### 2.4. BlurPool / Anti-Aliased Downsampling [5]
- **(a) Cơ chế & lý do:** **BlurPool** chèn bộ lọc thông thấp cố định (binomial kernel như `Tri-3` `[1,2,1]` hoặc `Bin-5` `[1,4,6,4,1]`, không học tham số) ngay trước các phép giảm kích thước stride-2 (`MaxPool`, conv 3×3 stride-2, shortcut) để giảm hiện tượng răng cưa tín hiệu (*aliasing*) và khôi phục tính bất biến dịch chuyển (*shift-invariance*). *Suy luận:* Hữu ích cho domain `real_world` (vật thể lệch tâm/khung hình đa dạng) và đóng vai trò regularizer ngầm không thêm tham số.
- **(b) Bằng chứng gốc (ImageNet [5]):** R50 chuẩn 76,16% → `Rect-2` 76,81% (+0,65%), `Tri-3` **76,83%** (+0,67%), `Bin-5` **77,04%** (+0,88%); 0 tham số học thêm.
- **(c) Dữ liệu nhỏ:** Chưa kiểm chứng số liệu R50 riêng cho tập nhỏ trong [5].
- **(d) Độ khó tự viết:** Thấp (~20 dòng depthwise conv cố định với buffer kernel đã chuẩn hóa).
- **(e) Rủi ro:** Tăng ~10–20% wall-time trên T4 (depthwise conv thêm ở các tầng độ phân giải cao); kernel quá rộng (`Bin-5`) có thể làm mờ chi tiết mịn (mép/chữ trên lon).

### 2.5. ResNeXt / Grouped Convolution [6]
- **(a) Cơ chế & lý do:** Thay conv 3×3 đơn trong Bottleneck bằng $C=32$ nhóm song song (*cardinality*, cấu hình `32×4d`), tăng đa dạng biểu diễn với cùng mức FLOPs. *Suy luận:* Không trực tiếp giải quyết vấn đề thiếu dữ liệu (capacity hiện đã dư).
- **(b) Bằng chứng gốc (ImageNet, Table 3 [6]):** R50 error 23,9% → ResNeXt-50 `32×4d` **22,2%** (**+1,7%** top-1); ~25,0M tham số, ~4,2G FLOPs.
- **(c) Dữ liệu nhỏ [6]:** Chỉ báo cáo biến thể ResNeXt-29 (32×32) trên CIFAR-10/100, không báo cáo R50.
- **(d) Độ khó tự viết:** Rất thấp (chỉ đổi `groups=32` và độ rộng bottleneck `4*32=128` ở stage 1).
- **(e) Rủi ro:** Conv 32 nhóm chạy kém tối ưu hơn conv đặc trên GPU T4 (~1,25–1,4× wall-time) dù FLOPs tương đương.

### 2.6. Res2Net [7]
- **(a) Cơ chế & lý do:** Chia kênh sau conv 1×1 thành $s=4$ phần, mỗi phần qua conv 3×3 nối tiếp cộng dồn từ phần trước (`26w×4s`), tạo nhiều kích thước trường nhìn (*multi-scale receptive field*) ngay trong một block. *Suy luận:* Có thể giúp phân biệt hình dáng tổng thể lẫn chi tiết nhỏ (ví dụ hộp bìa vs bao bì giấy).
- **(b) Bằng chứng gốc (ImageNet [7]):** Res2Net-50 `26w×4s` đạt **77,99%** top-1 (error 22,01%), ~25,7M tham số, ~4,2G FLOPs.
- **(c) Dữ liệu nhỏ (CIFAR-100, Table 4 [7]):** Res2NeXt-29 `6c×24w×4s` (24,3M) đạt error **16,98%** so với baseline ResNeXt-29 (34,4M) **17,90%** (-0,92% error với ít tham số hơn 30%).
- **(d) Độ khó tự viết:** Trung bình (~40 dòng; cần xử lý cẩn thận trường hợp `stride=2` dùng `AvgPool` ở nhánh đầu).
- **(e) Rủi ro:** Vòng lặp tuần tự qua 4 nhánh làm giảm song song hóa GPU (~1,35–1,5× wall-time trên T4).

### 2.7. SiLU (Swish) [8] và GELU [9] thay ReLU
- **(a) Cơ chế & lý do:** Hàm kích hoạt trơn, không đơn điệu ($\text{SiLU}(x)=x\sigma(x)$; $\text{GELU}(x)=x\Phi(x)$), tránh "chết neuron" (*dying ReLU*). *Suy luận:* Ít tác động vào nút thắt thiếu dữ liệu.
- **(b) Bằng chứng gốc:** Swish [8] tăng +0,6% (Inception-ResNet-v2) đến +0,9% (Mobile NASNet-A) trên ImageNet; **nhưng** trong ablation hiện đại hóa R50 của ConvNeXt [10], thay ReLU bằng GELU **không đổi accuracy** (*"accuracy remains unchanged"*).
- **(c) Dữ liệu nhỏ [9]:** GELU trên CIFAR-10 (CNN nông) giảm error 8,16% → 7,89%; trên CIFAR-100 (Wide ResNet) giảm 21,77% → 20,74%. Swish trên CIFAR-100 bám sát/nhỉnh hơn ReLU [8].
- **(d) Độ khó tự viết:** Rất thấp (đổi `nn.ReLU` → `nn.SiLU`/`nn.GELU`).
- **(e) Rủi ro:** Không hỗ trợ `inplace=True` như ReLU nên tăng VRAM activation và chậm hơn ~5–10%, trong khi lợi ích trên R50 nhỏ hoặc bằng 0.

### 2.8. Large-kernel Depthwise Convolution (7×7 DWConv) [10]
- **(a) Cơ chế & lý do:** ConvNeXt [10] chuyển khối ResNet sang *inverted bottleneck* (mở rộng kênh ở giữa) và đưa conv chiều sâu (*depthwise*) 7×7 lên đầu block để mở rộng trường nhìn giống Swin Transformer.
- **(b) Bằng chứng gốc (ImageNet, 300 ep [10]):** Trên khung ConvNeXt, tăng kernel từ 3×3 (79,9%) → 5×5 (80,4%) → **7×7 (80,6%, +0,7%)** rồi bão hòa.
- **(c) Dữ liệu nhỏ:** Chưa kiểm chứng cho R50 train từ đầu trên ~8k ảnh.
- **(d) Độ khó tự viết:** Trung bình (phải đổi sang inverted bottleneck + LayerNorm/BN mới phát huy tác dụng, không còn là Bottleneck ResNet chuẩn).
- **(e) Rủi ro:** Kernel lớn làm yếu thiên kiến quy nạp cục bộ (*local inductive bias*), dễ overfit khi dữ liệu ít và lệ thuộc lịch dài (300 ep + Mixup/CutMix).

### 2.9. Dropout trước lớp FC [11]
- **(a) Cơ chế & lý do:** Đặt `nn.Dropout(p)` ngay trước `self.fc` (sau GAP 2048 chiều) để ngẫu nhiên tắt đặc trưng mức cao, giảm đồng thích nghi (*co-adaptation*) ở tầng phân loại cuối. *Suy luận:* Rất hợp ngữ cảnh train acc 99% với 30 lớp trên vector 2048 chiều, không đụng vào phân bố ảnh như Mixup.
- **(b) Bằng chứng gốc:** ResNet-RS-50 dùng **Dropout 0,25** (và StochDepth 0,0) đạt 78,8% ở 160×160 [11]; ResNet Strikes Back A1–A3 không dùng Dropout vì đã có Mixup/CutMix mạnh [12]. Chi phí: 0 tham số, 0 FLOPs.
- **(c) Dữ liệu nhỏ:** Hiệu quả phổ biến nhưng chưa có ablation riêng R50 trên WasteWise (chưa kiểm chứng).
- **(d) Độ khó tự viết:** Tối giản (1 dòng code).
- **(e) Rủi ro:** `p > 0,3` có thể làm chậm hội tụ trong 100 epoch; khuyến nghị `p = 0,2`.

### 2.10. SK-Net (*Selective Kernel Networks*) [13]
- **(a) Cơ chế & lý do:** Tạo hai nhánh conv (3×3 và 5×5, thực thi bằng 3×3 dilation=2) rồi dùng cơ chế attention mềm chọn trọng số nhánh theo từng ảnh để điều chỉnh trường nhìn động.
- **(b) Bằng chứng gốc (ImageNet [13]):** SKNet-50 (trên nền ResNeXt-50) đạt **79,21%** (error 20,79%, **27,5M** tham số, **4,47G** FLOPs), vượt SE-ResNeXt-50 (error 21,12%).
- **(c) Dữ liệu nhỏ (CIFAR-10/100 [13]):** SKNet-29 giảm error CIFAR-10 từ 3,87% → **3,47%** và CIFAR-100 từ 18,56% → **17,33%** (trung bình 10 run).
- **(d) Độ khó tự viết:** Trung bình (~35 dòng: 2 nhánh grouped/dilated conv + fuse + softmax attention).
- **(e) Rủi ro:** Thêm ~2M tham số, tốn VRAM và chậm ~1,4–1,6× trên T4.

### 2.11. Bài học từ "ResNet strikes back" [12] và ResNet-RS [11]
- **Sự thật từ nguồn:** ResNet Strikes Back đẩy R50 chuẩn từ ~76% lên **78,1%** (A3, 100 ep), **79,8%** (A2, 300 ep) và **80,4%** (A1, 600 ep) hoàn toàn nhờ recipe (LAMB/AdamW, cosine, RandAugment, Mixup/CutMix+BCE, StochDepth 0,05) mà không đổi kiến trúc [12]. ResNet-RS tách rõ: trên R200 (90 ep, 79,0%), recipe + Dropout + StochDepth đưa lên **82,2–82,5%**, sau đó **ResNet-D + SE** cộng thêm **+0,9–1,2%** lên **83,4%** (Table 1 [11]); Table 2 nhấn mạnh phải **giảm weight decay** khi tăng regularization.
- **Suy luận cho WasteWise-30:** Vì recipe của repo đã cố định (AdamW, WD 0,05, TrivialAugmentWide, RandomErasing, EMA) và Mixup/CutMix đã thất bại ở 100 ep, phần kiến trúc có tỷ lệ lợi ích/chi phí cao nhất kế thừa từ hai bài báo này là **ResNet-D + channel attention siêu nhẹ (ECA) + regularization cấu trúc nhẹ (DropPath + Dropout)**.

## 3. Đề xuất 3 cấu hình "Custom ResNet-50" xếp hạng

Theo khung `ai-research-explore`, cả 3 cấu hình đều là **giả thuyết trước thực nghiệm** trên mốc cố định (ResNet-50 100 ep, split `66e614e382c1`), được xếp hạng theo: *kỳ vọng cải thiện, chi phí T4, bề mặt sửa code (patch surface), rủi ro đánh giá và khả năng hoàn tác (rollback)*. Mọi cấu hình giữ nguyên khung 4 stage `(3, 4, 6, 3)`, `kaiming_normal_`, `zero-init` BN cuối mỗi block và recipe 100 epoch của baseline (~23,6M tham số, ~1,8 giờ/seed trên T4).

| Hạng | Tên cấu hình | Thay đổi chính xác so với baseline | Tham số / Thời gian T4 | Lý do ưu tiên, patch surface & rủi ro |
|---|---|---|---|---|
| **1** | **ResNet50-D + ECA + Reg** *(Ưu tiên nhất)* | (1) Stem 3× `Conv3x3` (3→32 s=2, 32→32, 32→64) + MaxPool [1, 15]; (2) Shortcut stride-2 dùng `AvgPool2d(2,2) → Conv1x1(s=1) → BN`; (3) Gắn `ECA` (`Conv1d` adaptive $k$) sau `bn3` mỗi Bottleneck [3, 16]; (4) `DropPath` tuyến tính $0\to0,10$ [4]; (5) `Dropout(0,2)` trước `fc` [11]. | ~23,62M (+0,1%) · **~1,10–1,15×** (~2,0 giờ/seed) | **Lý do:** Đánh trúng cả 2 điểm yếu — giữ chi tiết mịn (D+ECA, hầu như không tăng tham số) và giảm overfit 99%→75% (DropPath+Dropout nhẹ). **Patch:** nhỏ (~40 dòng), rollback từng cờ độc lập. **Rủi ro:** Gộp DropPath+Dropout với TAW+Erasing có thể hơi chặt ở 100 ep → cần ablation tách trước. |
| **2** | **ResNet50-D + BlurPool(Tri-3) + ECA + Dropout(0,2)** | Như Hạng 1 nhưng chèn `BlurPool(Tri-3)` [5, 17] trước `MaxPool` và thay `stride=2` của `Bottleneck.conv2` bằng `conv2(s=1) → BlurPool(Tri-3, s=2)`; giữ `AvgPool2d(2,2)` ở shortcut; hạ `DropPath` xuống `0,05` (hoặc 0). | ~23,62M (+0,1%) · **~1,20–1,30×** (~2,2–2,3 giờ/seed) | **Lý do:** Nhắm vào khoảng cách ~8 điểm giữa `real_world` và `default` bằng bất biến dịch chuyển + regularization ngầm. **Patch:** vừa (~60 dòng). **Rủi ro:** Chậm hơn Hạng 1; lọc mờ ở stem có thể làm dịu mép lon/nhãn chữ. |
| **3** | **ResNet50-D + Res2Net(26w×4s) + ECA + Dropout(0,2)** | Thay `conv2` 3×3 của Bottleneck bằng khối đa tỷ lệ `Res2Net` (`scale=4, baseWidth=26`) [7, 18], kết hợp ResNet-D + ECA + `Dropout(0,2)`. | ~23,7M (+0,4%) · **~1,35–1,50×** (~2,5–2,7 giờ/seed) | **Lý do:** Trường nhìn đa tỷ lệ hỗ trợ cặp nhầm cần cả dáng tổng thể lẫn chi tiết (hộp vs bao bì), có bằng chứng CIFAR-100. **Patch:** lớn hơn (~80 dòng), khó debug shape stride-2. **Rủi ro:** Sát trần 1,5× thời gian T4. |

**Kỹ thuật ít khả năng giúp (không nên tốn quota T4):**
- **ResNet-B:** Đã có sẵn trong baseline.
- **SE (r=16):** Thêm ~2,5M tham số dễ overfit trên 8k ảnh, kém kinh tế hơn ECA (+80 tham số).
- **SiLU / GELU:** Không đổi accuracy trên R50 trong [10], lại mất `inplace=True` làm tăng VRAM và chậm ~5–10%.
- **Large-kernel depthwise (7×7):** Phá kiến trúc ResNet chuẩn, yếu inductive bias cục bộ, dễ overfit khi dữ liệu ít và đòi hỏi lịch 300 ep.
- **ResNeXt (32×4d) & SK-Net:** Tốn 1,3–1,6× wall-time trên T4, tăng tham số/độ phức tạp mà không giải quyết trực tiếp bài toán thiếu dữ liệu.

## 4. Kế hoạch đánh giá công bằng & ngân sách GPU

- **Khóa điều kiện chung:** Giữ nguyên split fingerprint `66e614e382c1`, recipe 100 epoch (5 warmup + cosine, AdamW lr 1e-3, wd 0,05, EMA 0,998, AMP), không dùng thêm dữ liệu hay TTA. **Chống rò rỉ:** mọi quyết định chọn kiến trúc và best epoch chỉ dựa trên **val macro-F1**; không xem đường test theo epoch để điều chỉnh; tập test chỉ báo cáo 1 lần sau khi chốt.
- **Bước 0 — Hoàn tất baseline (1,8 GPU-giờ):** Chạy nốt **seed 777** của ResNet-50 baseline 100 ep để đủ 3 seed đối chứng (`42 / 123 / 777`).
- **Bước 1 — Sàng lọc tối thiểu trên seed 42 (tách từng yếu tố, ~7,6 GPU-giờ):**
  1. `A1`: Baseline + **ResNet-D** (~1,9h) — kiểm tra riêng tác dụng bảo toàn chi tiết.
  2. `A2`: Baseline + **ECA** (~1,85h) — kiểm tra riêng channel attention.
  3. `A3`: Baseline + **DropPath(0,1) + Dropout(0,2)** (~1,8h) — kiểm tra riêng regularization cấu trúc.
  4. `A4`: Gộp các thành phần dương ở A1–A3 (mục tiêu: Hạng 1 đầy đủ, ~2,0h). *(Nếu A4 chưa đạt ≥ +1,5 val F1 so với baseline seed 42 hoặc `real_world` còn tụt, mở nhánh tùy chọn `A5`: Hạng 2 với BlurPool Tri-3, +2,2h).*
- **Bước 2 — Xác nhận 3 seed cho ứng viên tốt nhất (~4,0 GPU-giờ):** Chỉ chạy thêm 2 seed **`123` và `777`** cho mô hình thắng Bước 1 (vì seed 42 đã chạy ở Bước 1; ghi rõ seed 42 là seed sàng lọc, hai seed `123/777` là phần xác nhận sạch).
- **Ngưỡng tin cậy, effect size & kiểm định (`statistical-analysis`):**
  - *Định nghĩa đại lượng ước lượng (estimand) & đơn vị mẫu:* (i) Mức seed ($n=3$ ghép cặp): hiệu $\Delta_s = \text{F1}_{\text{cand},s} - \text{F1}_{\text{base},s}$ với $df=2$ ($t_{0,975,2}=4,303$). Với std baseline ~0,5–1,0 điểm (nếu $s_\Delta\approx0,7$), khoảng tin cậy 95% rộng tới $\bar{\Delta}\pm 1,74$ điểm nên paired $t$-test ở $n=3$ có lực thống kê rất thấp; cần báo **trung bình $\bar{\Delta}\pm s_\Delta$**, **effect size Cohen's $d_z=\bar{\Delta}/s_\Delta$** (có dấu), và giữ quy tắc thực dụng **$\bar{\Delta}\ge +2,0$ điểm val macro-F1 & thắng cả 3 seed**.
  - *Mức ảnh trên tập test ($N=1.181$):* Dùng **McNemar's test** ghép cặp trên từng seed (bản exact binomial nếu tổng cặp bất đồng $b+c < 25$, hiệu chỉnh liên tục nếu $\ge 25$; repo đã dùng), báo thêm **effect size** là tỷ số chênh $OR=b/c$ và hiệu accuracy kèm 95% CI, cùng breakdown `default` vs `real_world` và F1 trên 5 cặp lớp hay nhầm.
  - *Kiểm soát chọn lọc (multiplicity):* Ghi nhãn rõ `A1–A5` trên seed 42 là **sàng lọc khám phá** (có selection bias trên seed 42); báo riêng hai seed **`123` và `777`** như phần kiểm chứng sạch bên cạnh trung bình 3 seed.
- **Tổng ngân sách ước tính:** **~13,4 GPU-giờ** cho lộ trình chính (Bước 0 + A1–A4 + xác nhận 2 seed) hoặc **~15,6 GPU-giờ** nếu thử thêm Hạng 2 — nằm gọn trong hạn mức tuần Kaggle T4 (mỗi kernel chỉ chạy tối đa 2 seed ≤ 4,5 giờ để tránh lỗi `Kernel died` sau ~5 giờ).

## Nguồn

1. He et al. (2019), *Bag of Tricks for Image Classification with Convolutional Neural Networks*, CVPR 2019 — https://arxiv.org/abs/1812.01187
2. Hu et al. (2018), *Squeeze-and-Excitation Networks*, CVPR 2018 — https://arxiv.org/abs/1709.01507
3. Wang et al. (2020), *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*, CVPR 2020 — https://arxiv.org/abs/1910.03151
4. Huang et al. (2016), *Deep Networks with Stochastic Depth*, ECCV 2016 — https://arxiv.org/abs/1603.09382
5. Zhang (2019), *Making Convolutional Networks Shift-Invariant Again*, ICML 2019 — https://arxiv.org/abs/1904.11486
6. Xie et al. (2017), *Aggregated Residual Transformations for Deep Neural Networks* (ResNeXt), CVPR 2017 — https://arxiv.org/abs/1611.05431
7. Gao et al. (2021), *Res2Net: A New Multi-Scale Backbone Architecture*, IEEE TPAMI — https://arxiv.org/abs/1904.01169
8. Ramachandran et al. (2017), *Searching for Activation Functions* (Swish/SiLU) — https://arxiv.org/abs/1710.05941
9. Hendrycks & Gimpel (2016), *Gaussian Error Linear Units (GELUs)* — https://arxiv.org/abs/1606.08415
10. Liu et al. (2022), *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022 — https://arxiv.org/abs/2201.03545
11. Bello et al. (2021), *Revisiting ResNets: Improved Training and Scaling Strategies* (ResNet-RS), NeurIPS 2021 — https://arxiv.org/abs/2103.07579
12. Wightman, Touvron & Jégou (2021), *ResNet strikes back: An improved training procedure in timm* — https://arxiv.org/abs/2110.00476
13. Li et al. (2019), *Selective Kernel Networks* (SK-Net), CVPR 2019 — https://arxiv.org/abs/1903.06586
14. TorchVision ResNet v1.5 (nguồn chính thức) — https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
15. `timm` ResNet (`resnet50d`, `ecaresnet50d`, `resnetrs50`) — https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/resnet.py
16. ECA-Net (repo tác giả) — https://github.com/BangguWu/ECANet
17. BlurPool / Antialiased CNNs (repo tác giả) — https://github.com/adobe/antialiased-cnns
18. Res2Net (repo tác giả) — https://github.com/Res2Net/Res2Net-PretrainedModels
19. SK-Net (repo tác giả) — https://github.com/implus/SKNet

## Skill đã dùng theo từng bước

1. **`research` + `paper-lookup` + `read-arxiv-paper` + `huggingface-papers` (Bước 1–2 — tra cứu bài gốc, số liệu & repo chính thức):** Đã đọc quy trình các skill để định danh chuẩn arXiv ID, trích số liệu từ bảng/mục gốc và đối chiếu repo tác giả + `torchvision`/`timm`. *Lưu ý môi trường:* shell mặc định của phiên vẫn trỏ vào thư mục cũ đã xóa (`cnntention`) nên không chạy trực tiếp `curl`/script Python của `paper-lookup`/`read-arxiv-paper`/`huggingface-papers`; toàn bộ truy xuất bài báo và repo chính thức được thực hiện trực tiếp qua `search_web` giới hạn miền `arxiv.org` và `github.com`.
2. **`literature-review` (Bước 3 — tổng hợp & giới hạn bằng chứng):** Tổ chức tổng hợp theo 3 trục chủ đề, đối chiếu nhất quán giữa ImageNet và tập nhỏ (CIFAR), tách bạch sự thật từ nguồn với suy luận và ghi rõ mục chưa kiểm chứng. (Không cần chạy `deep-research` riêng vì đã truy xuất trực tiếp mã nguồn `torchvision`/`timm` trên GitHub.)
3. **`ai-research-explore` (Bước 4 — chọn & xếp hạng 3 cấu hình):** Neo vào `current_research` (`docs/results.md`, `training/waste30-clean-resnet.ipynb`), đánh giá ứng viên theo *expected gain, cost, patch surface, rollback ease*, giữ trạng thái giả thuyết trước khi chạy ablation.
4. **`statistical-analysis` (Bước 5 — thiết kế kế hoạch đánh giá 3 seed):** Xác định rõ estimand & đơn vị mẫu (seed vs ảnh), phân tích độ rộng 95% CI ở $df=2$, bổ sung effect size (Cohen's $d_z$, McNemar odds ratio $b/c$) và tách bạch pha sàng lọc khám phá (seed 42) với pha xác nhận (seed 123/777).
5. Không dùng `autoresearch`, không sửa file khác và không chạy training theo đúng brief.

## Kiểm tra độc lập (Claude, 2026-12-17)

Đã đối chiếu trực tiếp với trang HTML của bài gốc (ar5iv) và code của repo:
- **Khớp nguồn:** *Bag of Tricks* Table 5 (R50 76,21 / B 76,66 / C 76,87 / D 77,16; bài còn nói R50-D chỉ chậm ~3% khi train, thấp hơn ước lượng 5–8% ở mục 2.1); ECA-Net50 77,48% top-1 với 24,37M tham số; Stochastic Depth CIFAR-10 6,41 → 5,25 và CIFAR-100 27,76 → 24,98.
- **Khớp code:** baseline đã là ResNet-B (stride nằm ở conv 3×3 của Bottleneck).
- **Chưa xác nhận được:** các số top-1 của BlurPool (76,16 / 76,81 / 76,83 / 77,04) không xuất hiện trong trang bài gốc mà mình mở được; coi là chưa kiểm chứng cho tới khi đối chiếu với bảng gốc.
- **Chưa kiểm tra lại:** số liệu SE, ResNeXt, Res2Net, SK-Net, ConvNeXt, ResNet-RS, ResNet strikes back.
- **Là ước lượng của agy, không có trong nguồn:** mọi hệ số thời gian T4 (1,10–1,50×), "~40 dòng code", "+0,1% tham số". Phần "đã mở trang đọc" cũng không đúng hoàn toàn: agy ghi ở mục Skill rằng chỉ dùng `search_web` giới hạn miền.
- **Điểm cần cân nhắc khi chọn ứng viên:** Hạng 1 gộp DropPath + Dropout, hai regularizer. Mixup/CutMix + SAM (cũng là regularizer) đã không giúp ở 100 epoch, nên A3 có thể không giúp; cần chạy tách riêng như kế hoạch ở mục 4.
