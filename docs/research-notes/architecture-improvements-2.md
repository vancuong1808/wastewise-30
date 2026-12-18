# Nghiên cứu cải tiến kiến trúc (Phần 2): Trích xuất & Tổng hợp đặc trưng cho WasteWise-30

Phạm vi: mở rộng `docs/research-notes/architecture-improvements.md` (không lặp lại ResNet-D, SE/ECA, DropPath, BlurPool, ResNeXt, Res2Net, SiLU/GELU, large-kernel DWConv, SK-Net). Mọi số liệu trích trực tiếp từ bản HTML đầy đủ (ar5iv) của bài báo gốc; tách rõ **sự thật từ nguồn** và **suy luận**. Mọi hệ số thời gian T4 và số dòng code đều là **ước lượng** kỹ thuật (chưa benchmark trên T4).

## 1. Backbone & module trích xuất đặc trưng (Feature Extraction)

### 1.1. ResNeSt (*Split-Attention Networks*, Zhang et al., 2020) [1]
- **Cơ chế & lý do:** Chia nhóm kênh trong Bottleneck thành $R$ nhánh con (*radix*, mặc định $R=2$) rồi áp dụng attention mềm giữa các nhánh (kiểu SK-Net + ResNeXt trên nền ResNet-D). *Suy luận:* Nắm tốt đồng thời đặc trưng cục bộ và tương quan chéo kênh, nhưng tăng thêm tham số (+2M) nên có nguy cơ overfit trên 8k ảnh.
- **Sự thật từ nguồn (ImageNet, Table 1 [1]):** Trên cùng recipe có Mixup+AutoAug, ResNetD-50 đạt **79,41%** (25,6M, 4,34G FLOPs) → `ResNeSt-50-fast` (`2s1x64d`) đạt **80,64%** (+1,23%; 27,5M, 4,34G, throughput V100 giảm từ 688,2 → 533,0 img/s, ~1,29× chậm hơn) → `ResNeSt-50` đạt **81,13%** (27,5M, 5,39G). Dữ liệu nhỏ train từ đầu: *chưa kiểm chứng* trong [1].
- **Chi phí, tự viết & rủi ro:** **Ước lượng** ~1,35–1,55× thời gian T4; độ khó trung bình (~60 dòng); rủi ro overfit + chi phí gần trần.

### 1.2. CBAM (*Convolutional Block Attention Module*, Woo et al., 2018) [2]
- **Cơ chế & lý do:** Gắn tuần tự *Channel Attention* (dùng cả AvgPool + MaxPool qua MLP nén $r=16$) rồi *Spatial Attention* (nối Avg+Max theo kênh qua `Conv 7×7`) sau mỗi block. *Suy luận:* Nhánh spatial giúp tập trung vào đúng vật thể rác trong ảnh `real_world`, nhưng nhánh channel MLP thêm ~2,5M tham số (dễ overfit hơn ECA).
- **Sự thật từ nguồn (ImageNet, Table 1–3 [2]):** R50 top-1 error **24,56%** (25,56M, 3,86G) → +SE 23,14% (28,09M) → +CBAM **22,66%** (+1,90% top-1 vs R50, +0,48% vs SE; 28,09M, 3,864G). Dữ liệu nhỏ: *chưa kiểm chứng* trong [2].
- **Chi phí, tự viết & rủi ro:** **Ước lượng** ~1,10–1,18× T4; dễ tự viết (~25 dòng). *Suy luận:* Nếu dùng, nên chỉ lấy nhánh **Spatial Attention 7×7** (~98 tham số/block) ghép cùng ECA thay vì dùng đủ CBAM.

### 1.3. BoTNet (*Bottleneck Transformers*, Srinivas et al., 2021) [3]
- **Cơ chế & lý do:** Giữ CNN ở Stage 1–3, chỉ thay `Conv 3×3` ở 3 block Stage 4 bằng *Multi-Head Self-Attention* (MHSA) có mã hóa vị trí tương đối 2D (*2D relative position encoding*). *Suy luận:* Bảo toàn thiên kiến cục bộ (*local inductive bias*) của CNN ở độ phân giải cao (tốt cho 8k ảnh) đồng thời thêm tương tác toàn cục trên $7\times 7=49$ token ở stage cuối để phân biệt hình dáng tổng thể (chai nước vs lon, nắp vs hộp).
- **Sự thật từ nguồn (ImageNet [3]):** Lịch **100 ep** chuẩn (Table 9): R50 **76,8%** (25,5M, 3,86G) → `BoT50` **77,0%** (+0,2%, **20,8M**, 3,79G) → `BoT-S1-50` (bỏ stride-2 cuối, map 14×14) **77,7%** (+0,9%, 20,8M, 4,27G). Lịch 200 ep + RandAugment (Table 10): R50 77,7% → `BoT50` **78,3%** (+0,6%) → `BoT-S1-50` **79,1%** (+1,4%). Dữ liệu nhỏ: *chưa kiểm chứng* trong [3].
- **Chi phí, tự viết & rủi ro:** Ít tham số hơn R50 (-4,7M); **ước lượng** ~1,15–1,30× T4 (`BoT50`) hoặc ~1,4–1,6× (`BoT-S1-50`); độ khó trung bình (~50 dòng cho relative pos encoding). Rủi ro: lợi ích ở 100 ep khá khiêm tốn (+0,2% nếu giữ stride-2).

### 1.4. CoAtNet (*Hybrid Conv + Attention*, Dai et al., 2021) [4]
- **Cơ chế & lý do:** Ghép MBConv (Stage 1–2) với Transformer relative-attention (Stage 3–4, bố cục `C-C-T-T`). *Suy luận:* Thiết kế cân bằng giữa tổng quát hóa và dung lượng, nhưng hai stage cuối đều là attention nên nặng và phụ thuộc lịch dài.
- **Sự thật từ nguồn (ImageNet-1K only, 300 ep, Table 4 [4]):** `CoAtNet-0` đạt **81,6%** (25M, 4,2B FLOPs, $224^2$); `CoAtNet-1` **83,3%** (42M, 8,4B). Dữ liệu nhỏ ~8k train từ đầu: *chưa kiểm chứng*.
- **Chi phí, tự viết & rủi ro:** **Ước lượng** ~1,6–2,0× T4; tự viết phức tạp (~150+ dòng, thay toàn bộ backbone); rủi ro underfit/khó hội tụ trong 100 ep trên 8k ảnh.

### 1.5. RegNet (Radosavovic et al., 2020) [5] & EfficientNet/MBConv (Tan & Le, 2019) [6]
- **RegNet [5]:** Thiết kế không gian mạng chuẩn hóa theo quy luật tuyến tính độ rộng; `RegNetY` gắn thêm SE. *Sự thật từ nguồn (ImageNet **100 ep**, Table 3–4 [5]):* R50 error **23,2±0,09%** (4,1G, 12,2h) → `RegNetX-4.0GF` **21,4±0,19%** (22,1M, 4,0G, 17,1h) → `RegNetY-4.0GF` **20,6±0,08%** (**79,4% top-1**, +2,6% so với R50 cùng 100 ep; **20,6M**, 4,0G, 16,8h — chậm hơn R50 **1,38×** trong đo đạc bài gốc). Độ khó tự viết: trung bình (~80 dòng). Rủi ro: thay toàn bộ backbone, mất khung ResNet-50 custom.
- **EfficientNet / MBConv [6]:** Dùng *inverted residual* (MBConv + depthwise conv + SE) kết hợp mở rộng đồng thời độ sâu/rộng/độ phân giải. *Sự thật từ nguồn (ImageNet, Table 2 [6]):* `B0` **77,1%** (5,3M, 0,39B), `B3` **81,6%** (12M, 1,8B, $300^2$), `B4` **82,9%** (19M, 4,2B, $380^2$) vs R50 76,0%. Trên tập nhỏ (CIFAR/Cars/Aircraft [6]), bài chỉ báo cáo **transfer learning**, *không* train từ đầu. Rủi ro: depthwise conv nhiều activation nên chậm trên GPU so với FLOPs (**ước lượng** ~1,4–1,8× T4 ở B3/B4) và nhạy với lịch/LR khi train từ đầu.

### 1.6. ConvNeXt nhỏ (Liu et al., 2022; Woo et al., 2023) [7, 8]
- **Cơ chế & lý do:** Backbone thuần CNN hiện đại hóa (patchify stem 4×4, inverted bottleneck DWConv 7×7, LayerNorm, GRN ở V2). *Suy luận:* Giảm tham số (Atto/Pico/Nano 3,7–15,6M) giúp giảm overfit về mặt dung lượng, nhưng patchify 4×4 và DWConv 7×7 làm yếu thiên kiến cục bộ.
- **Sự thật từ nguồn (ImageNet 300 ep supervised [7, 8]):** `ConvNeXt-T` (28,6M, 4,5G) **82,1%** vs R50 enhanced 78,82% [7]. Bản nhỏ trong [8] (Table 11): V1/V2-Atto (3,7M, 0,55G) **75,7 / 76,2%**, Femto (5,2M, 0,78G) **77,5 / 78,0%**, Pico (9,1M, 1,37G) **79,5 / 79,7%**, Nano (15,6M, 2,45G) **80,8 / 81,2%**. Dữ liệu nhỏ 8k ở 100 ep: *chưa kiểm chứng*.
- **Chi phí, tự viết & rủi ro:** **Ước lượng** ~0,8–1,3× T4 (Pico–Tiny); độ khó trung bình (~90 dòng). Rủi ro lớn: lệ thuộc lịch dài (300 ep) + Mixup/CutMix.

### 1.7. ViT cho dữ liệu nhỏ: DeiT [9], ConViT [10], Swin nhỏ [11, 12], CCT [13]
- **Cảnh báo chung (sự thật từ nguồn):** Transformer thuần **rất kém khi train từ đầu trên ít dữ liệu** do thiếu tính bất biến dịch chuyển và thiên kiến cục bộ.
  - **DeiT** [9]: `DeiT-Ti` (5M, 72,2%) và `DeiT-S` (22M, 79,8%) cần **300 ep** ImageNet-1K và phụ thuộc sống còn vào Mixup+CutMix (bỏ cả hai tụt từ 81,8% → **75,8%**, Table 8 [9]).
  - **ConViT** [10]: Thêm *Gated Positional Self-Attention* (GPSA) khởi tạo như conv. Khi chỉ giữ **5% ImageNet (~64k ảnh)** (Table 2 [10]), `DeiT-S` sụp xuống **34,8%**, còn `ConViT-S` đạt **47,8%** (+13% tuyệt đối, vẫn rất thấp; 100% dữ liệu là 79,9% vs 81,4%).
  - **Swin nhỏ** [11, 12]: `Swin-T` (29M, 4,5G) đạt **81,3%** trên ImageNet 300 ep [11]. Nhưng train từ đầu trên tập nhỏ (Lee et al. [12], Table 2), `Swin` nhỏ (7,1M) chỉ đạt **76,87%** CIFAR-100 / **60,87%** Tiny-ImageNet — **thua `ResNet-110`** (1,7M: **79,86%** / **62,96%**); chỉ khi thêm SPT+LSA (`SL-Swin`, 10,2M) mới đạt **79,99%** / **64,95%**.
  - **CCT** (*Compact Convolutional Transformers* [13]): Thay patchify bằng **Convolutional Tokenizer** và thay `[CLS]` bằng **SeqPool**. Trên CIFAR-10/100 (300 ep, Table 1 [13]), `CCT-7/3×1` (3,76M) đạt **96,53% / 80,92%** (vượt ResNet-110); trên ImageNet 300 ep (Table 3), `CCT-14/7×2` (22,36M, 5,53G) đạt **80,67%**; trên Flowers-102 train từ đầu ($224^2$, Table 4) đạt **97,19%**.
- **Kết luận nhánh ViT (suy luận):** Không nên dùng DeiT/Swin thuần trên 8k ảnh 100 ep. Chỉ **CCT** (hoặc lai nhẹ kiểu **BoTNet**) có cơ sở khoa học cho dữ liệu nhỏ, nhưng CCT vẫn cần lịch dài hơn 100 ep nên rủi ro cao hơn cải tiến trên CNN.

## 2. Tổng hợp đặc trưng thay Global Average Pooling (Feature Aggregation)

GAP lấy trung bình đều mọi vị trí $7\times 7$ ở Stage 4 nên dễ làm loãng chi tiết phân biệt nhỏ (viền nắp, nhãn lon) bằng nền ảnh (`real_world`).

| Kỹ thuật | Cơ chế & lý do hợp bài toán fine-grained | Bằng chứng định lượng (sự thật từ nguồn) | Chi phí & tự viết | Rủi ro |
|---|---|---|---|---|
| **GeM** [14] (*Generalized Mean Pooling*) | $f_k=(\frac{1}{|\mathcal{X}_k|}\sum x^{p_k})^{1/p_k}$ ($p$ học được, khởi tạo $p=3$); nội suy mềm giữa GAP ($p=1$) và MaxPool ($p\to\infty$), tập trung vùng nổi bật thay vì nền. | Image retrieval Oxford5k/Paris6k (Table 1 [14]): GeM ($p=3$) đạt **67,9 / 83,2 mAP** vs SPoC/Avg (61,2 / 79,9) và MAC/Max (62,2 / 78,4). ImageNet R50 từ đầu: *chưa kiểm chứng*. | +1 (hoặc $C$) tham số, ~0 FLOPs; **ước lượng** ~1,01× T4; rất dễ (~10 dòng). | Cần `clamp(min=1e-6)` trong AMP tránh NaN gradient; lợi ích phân loại có thể nhỏ (+0,3–0,8%). |
| **Attention Pooling / SeqPool / Class-Attn** [13, 15] | **SeqPool** [13]: `Linear(d,1)→softmax` chấm trọng số từng ô $7\times 7$ rồi tổng có trọng số. **Class-Attn** (CaiT [15]): 1–2 tầng cross-attention từ query token vào patch. | CaiT Table 2 [15] (DeiT-S ImageNet): `[CLS]` từ đầu 79,9% → GAP **80,3%** → +1 tầng Class-Attn **80,8%** (+0,5%, +2M tham số). SeqPool trên R50: *chưa kiểm chứng* riêng. | SeqPool: +~2K tham số (**ước lượng** ~1,02× T4, ~12 dòng). Class-Attn: +2–4M tham số (**ước lượng** ~1,1× T4). | Class-Attn nặng dễ overfit 8k ảnh; **SeqPool** kinh tế hơn nhiều cho R50. |
| **Bilinear / Second-Order Pooling** [16, 17, 18] | Nắm tương quan bậc hai giữa các kênh (kết cấu bề mặt kim loại vs giấy, mẫu hình tinh). **B-CNN** [16] ($C^2$ quá lớn với R50); **CBP** [17] (Tensor Sketch nén); **iSQRT-COV** [18] (`Conv1x1` giảm kênh $d$ + hiệp phương sai + 5 bước Newton-Schulz căn bậc hai ma trận). | B-CNN VGG-D (Table 2 [16]): CUB/Aircraft/Cars tăng từ FC 70,4/76,6/79,8% → **84,0 / 86,9 / 90,6%**. CBP [17] giữ nguyên CUB error **16,00%**. **iSQRT-COV R50** [18]: ImageNet error **24,7% → 22,14%** (+2,56%, 32K chiều; bản nén $d=64$ 2K chiều: **23,73%**); CUB/Aircraft/Cars (pretrained) **88,1 / 90,0 / 92,8%** (bản 8K: **87,3 / 89,5 / 91,7%**). | Với $d=128$ (8.256 chiều): +~0,5M tham số; **ước lượng** ~1,20–1,35× T4; khó hơn (~60–80 dòng). | Bắt buộc chạy Newton-Schulz ở **`fp32`** ngoài AMP tránh NaN; vector 8K chiều dễ overfit `fc` nếu thiếu Dropout. |
| **Multi-Scale Fusion (FPN / Skip Stage 3+4)** [19] | Gộp đặc trưng Stage 3 ($14\times 14$, chi tiết mịn) và Stage 4 ($7\times 7$, ngữ nghĩa cao) qua lateral `Conv1x1` + pool rồi nối (`concat`), hoặc FPN top-down nhẹ `P4→P3`. | FPN [19] (COCO RPN, Table 1): tăng AR1k **+8,0 điểm** (lớn nhất ở vật thể nhỏ). Phân loại ảnh R50 từ đầu: *chưa kiểm chứng* trong [19]. | +~0,3M tham số (chiếu stage 3 xuống 256–512); **ước lượng** ~1,05–1,10× T4; dễ (~20 dòng). | Tăng nhẹ chiều vào `fc` (2048→2304/2560), cần Dropout giữ overfit. |
| **SPP** (*Spatial Pyramid Pooling*) [20] | Pool theo lưới đa mức (vd `1×1, 2×2, 4×4` → 21 ô) rồi nối phẳng, giữ bố cục không gian thô. | ImageNet single-size (Table 2 [20], ZF-5/Overfeat): giảm top-1 error **0,55–1,65%**. R50 hiện đại: *chưa kiểm chứng*. | Lưới `1×1+2×2` cho R50 tạo $2048\times 5 = 10.240$ chiều `fc` (+~0,3M cho 30 lớp); **ước lượng** ~1,03× T4; rất dễ (~10 dòng). | Phá bất biến dịch chuyển (bất lợi cho `real_world` lệch tâm) và tăng mạnh chiều `fc`. |

## 3. Học với nhãn mềm (Mixup / CutMix): kiến trúc, hàm loss & lý do thất bại trước đây

- **Sự thật từ nguồn — khi nào soft label mới có lợi:**
  1. **Cần lịch dài và/hoặc mạng đủ dung lượng:** Bài gốc Mixup [21] (Table 1) trên ImageNet R50 cho thấy ở **90 epoch**, Mixup ($\alpha=0,2$) hầu như không giúp (error 23,5% → **23,3%**, -0,2%), nhưng ở **200 epoch** giảm mạnh từ 23,6% → **22,1%** (**-1,5%**); tác giả viết rõ: *"models with higher capacities and/or longer training runs are the ones to benefit the most"*. CutMix [22] (Table 1, §4.1) cũng huấn luyện **300 epoch** để R50 tăng 76,3% → **78,6%** (+2,3%; Mixup +1,1%).
  2. **Hàm loss BCE thắng CE khi trộn hai lớp:** *ResNet Strikes Back* [23] (Table 6, A2 300 ep) chứng minh với Mixup+CutMix, chuyển từ softmax **CE** (79,18%) sang multi-label **BCE** đạt **79,85%** (**+0,67%**) vì ảnh trộn thực sự chứa hai vật thể đồng thời.
  3. **Kiến trúc ít inductive bias hưởng lợi nhiều nhất:** DeiT [9] (Table 8) tụt **-6,0%** (81,8% → 75,8%) khi tắt Mixup+CutMix — Transformer/attention cần soft label mạnh hơn hẳn CNN.
  4. **Hiệu chỉnh xác suất (Calibration):** Thulasidasan et al. [24] chứng minh Mixup giảm mạnh overconfidence (ECE), nhưng đồng thời làm tăng entropy mục tiêu.
  5. **Chồng nhiều regularizer ở lịch ngắn gây hại:** *ResNet Strikes Back* [23] (Table 7) cho thấy ở lịch **100 ep (A3)** đã có Mixup+CutMix, thêm Stochastic Depth (0,05/0,1) làm **giảm** top-1 từ 78,06% xuống **77,57% / 77,32%**, và thêm Label Smoothing cũng giảm (78,06% → 77,99%).
- **Giải thích thất bại Mixup/CutMix + SAM trên WasteWise-30 (suy luận có căn cứ):** Baseline repo chạy **100 ep** đã có sẵn **Label Smoothing 0,1 + TrivialAugmentWide + RandomErasing 0,15 + WD 0,05**; cộng thêm Mixup/CutMix (mềm hóa nhãn + trộn ảnh fine-grained dễ xóa chi tiết phân biệt) và **SAM** [25] (làm phẳng loss mạnh) tạo **over-regularization / underfitting trong 100 ep** — khớp trực tiếp với [21, 23]. *Khuyến nghị:* giữ tắt Mixup/CutMix ở lịch 100 ep CNN; chỉ mở lại thử nghiệm nếu (a) bỏ Label Smoothing + chuyển sang **BCE loss**, (b) tăng lịch ≥150–200 ep, hoặc (c) chạy trên nhánh có self-attention (BoTNet/CCT) mà **không** kèm SAM.

## 4. Đề xuất 3 cấu hình mạnh hơn (xếp hạng, chi phí T4 ≤ ~2×)

Ghi chú: Toàn bộ hệ số thời gian T4 dưới đây là **ước lượng** so với baseline R50 (~1,8h/seed 100 ep); *không* phải số đo từ bài báo. Lưu ý tách kiểm tra `DropPath` khi ghép Hạng 1 cũ vì [23] Table 7 cảnh báo regularizer chồng nhau ở 100 ep.

| Hạng | Cấu hình & quan hệ với Hạng 1 cũ (`R50-D+ECA+Reg`) | Thay đổi chính xác | Tham số & chi phí T4 (ước lượng) | Lý do & rủi ro |
|---|---|---|---|---|
| **1** | **`R50-D + ECA + Multi-Scale (S3+S4) + GeM`** *(Ghép trực tiếp lên Hạng 1 cũ)* | Giữ backbone `ResNet50-D + ECA` + `Dropout(0,2)` (bật/tắt `DropPath` qua ablation); thay GAP Stage 4 bằng **GeM** ($p_0=3$, học được) trên Stage 4 (2048) và nhánh tắt Stage 3 (`1024 → Conv1x1(256)+BN+ReLU → GeM`), nối 2304 chiều vào `fc`. | ~23,9M (+1,3%) · **ước lượng ~1,15–1,20×** (~2,1h/seed) | **Lý do:** Đánh thẳng vào lỗi fine-grained & `real_world`: giữ chi tiết $14\times 14$ (S3) và lọc nền bằng GeM, giữ trọn inductive bias CNN. **Rủi ro:** Hiệu quả GeM trên phân loại từ đầu chưa chắc chắn; cần `clamp` trong AMP. |
| **2** | **`R50-D + ECA + Compact iSQRT-COV`** *(Ghép trực tiếp lên Hạng 1 cũ)* | Giữ backbone `ResNet50-D + ECA`; sau Stage 4 thêm `Conv1x1(2048→128)+BN+ReLU` → covariance $128\times 128$ → **iSQRT-COV** (5 bước Newton-Schulz ở **`fp32`**) → tam giác trên (8.256 chiều) → `Dropout(0,3) → Linear(8256, 30)`. | ~24,1M (+2,1%) · **ước lượng ~1,25–1,40×** (~2,3–2,5h/seed) | **Lý do:** Bằng chứng fine-grained & kết cấu mạnh nhất [18] (hợp cặp thép/nhôm, bìa/hộp). **Rủi ro:** Dễ lỗi số học nếu quên ép `fp32` ngoài AMP; lớp `fc` 8.256 chiều có thể overfit trên 8k ảnh. |
| **3** | **`BoT50-D (MHSA Stage 4) + ECA (S1–3) + SeqPool`** *(Thay một phần backbone Hạng 1 cũ; phương án thay thuần CNN: `RegNetY-4.0GF + GeM`)* | Thay `Conv 3×3` ở 3 block Stage 4 của Hạng 1 cũ bằng **MHSA + 2D relative pos** (4 heads, giữ `stride=2` như `BoT50` [3]); giữ `ResNet-D + ECA` ở Stage 1–3; thay GAP bằng **SeqPool** [13] trên $7\times 7$ token. | **~19,0–21,0M** (nhỏ hơn R50) · **ước lượng ~1,20–1,35×** (~2,2–2,4h/seed) | **Lý do:** Bổ sung quan hệ toàn cục ở tầng ngữ nghĩa cao mà vẫn ít tham số hơn R50. **Rủi ro:** `BoT50` chỉ +0,2% ở 100 ep ImageNet [3], có thể cần 150 ep hoặc `BoT-S1` (tốn ~1,5×) mới thấy rõ khác biệt. |

## 5. Kế hoạch Ablation ngắn: tách lợi ích Extraction vs Aggregation (Head)

Giữ cố định split `66e614e382c1`, recipe 100 ep, chọn epoch theo val macro-F1 (không nhìn test). Dùng thiết kế **2×2 gọn trên seed 42** để sàng lọc, sau đó chạy xác nhận **seed 123 & 777** cho mô hình thắng (quy tắc thống kê giữ nguyên như Phần 1: báo $\bar{\Delta}\pm s_\Delta$, Cohen's $d_z$, McNemar trên test, ngưỡng $\bar{\Delta}\ge +2,0$ val F1 và thắng cả 3 seed):

1. `B0` (đã có): Baseline `R50` + GAP.
2. `E1` (Extraction-only): `R50-D + ECA` + GAP *(từ Phần 1, ~1,9h)* — đo riêng lợi ích trích xuất.
3. `H1` (Aggregation-only): Baseline `R50` + **Multi-Scale (S3+S4) + GeM** *(~1,9h)* — đo riêng lợi ích tổng hợp đặc trưng.
4. `H2` (Aggregation-only, fine-grained): Baseline `R50` + **Compact iSQRT-COV ($d=128$)** *(~2,2h)* — so trực tiếp GeM+MS vs Second-Order trên cùng backbone.
5. `E1+H*` (Combined): Ghép `E1` với head thắng ở `H1/H2` *(~2,1–2,4h)*. *(Tùy chọn `E2+H*`: mở `BoT50-D + SeqPool` nếu `E1+H*` < +1,5 val F1 so với `B0`.)*
- **Ngân sách sàng lọc mới (seed 42):** ~6,2–8,5 GPU-giờ (tái dụng `B0`, `E1`); xác nhận thêm 2 seed `123/777`: ~4,2–5,0 GPU-giờ → tổng **~10,5–13,5 GPU-giờ**, mỗi kernel Kaggle chạy tối đa 2 run (≤ 4,5h).

## Nguồn

1. Zhang et al. (2020), *ResNeSt: Split-Attention Networks* — https://arxiv.org/abs/2004.08955
2. Woo et al. (2018), *CBAM: Convolutional Block Attention Module*, ECCV 2018 — https://arxiv.org/abs/1807.06521
3. Srinivas et al. (2021), *Bottleneck Transformers for Visual Recognition* (BoTNet), CVPR 2021 — https://arxiv.org/abs/2101.11605
4. Dai et al. (2021), *CoAtNet: Marrying Convolution and Attention for All Data Sizes*, NeurIPS 2021 — https://arxiv.org/abs/2106.04803
5. Radosavovic et al. (2020), *Designing Network Design Spaces* (RegNet), CVPR 2020 — https://arxiv.org/abs/2003.13678
6. Tan & Le (2019), *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019 — https://arxiv.org/abs/1905.11946
7. Liu et al. (2022), *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022 — https://arxiv.org/abs/2201.03545
8. Woo et al. (2023), *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders*, CVPR 2023 — https://arxiv.org/abs/2301.00808
9. Touvron et al. (2021), *Training data-efficient image transformers & distillation through attention* (DeiT), ICML 2021 — https://arxiv.org/abs/2012.12877
10. d'Ascoli et al. (2021), *ConViT: Improving Vision Transformers with Soft Convolutional Inductive Biases*, ICML 2021 — https://arxiv.org/abs/2103.10697
11. Liu et al. (2021), *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV 2021 — https://arxiv.org/abs/2103.14030
12. Lee et al. (2021), *Vision Transformer for Small-Size Datasets* — https://arxiv.org/abs/2112.13492
13. Hassani et al. (2021), *Escaping the Big Data Paradigm with Compact Transformers* (CCT) — https://arxiv.org/abs/2104.05704
14. Radenović et al. (2019), *Fine-tuning CNN Image Retrieval with No Human Annotation* (GeM), TPAMI — https://arxiv.org/abs/1711.02512
15. Touvron et al. (2021), *Going deeper with Image Transformers* (CaiT), ICCV 2021 — https://arxiv.org/abs/2103.17239
16. Lin et al. (2015), *Bilinear CNNs for Fine-grained Visual Recognition*, ICCV 2015 — https://arxiv.org/abs/1504.07889
17. Gao et al. (2016), *Compact Bilinear Pooling*, CVPR 2016 — https://arxiv.org/abs/1511.06062
18. Li et al. (2018), *Towards Faster Training of Global Covariance Pooling Networks by Iterative Matrix Square Root Normalization* (iSQRT-COV), CVPR 2018 — https://arxiv.org/abs/1712.01034
19. Lin et al. (2017), *Feature Pyramid Networks for Object Detection* (FPN), CVPR 2017 — https://arxiv.org/abs/1612.03144
20. He et al. (2014), *Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition* (SPP), ECCV 2014 — https://arxiv.org/abs/1406.4729
21. Zhang et al. (2018), *mixup: Beyond Empirical Risk Minimization*, ICLR 2018 — https://arxiv.org/abs/1710.09412
22. Yun et al. (2019), *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*, ICCV 2019 — https://arxiv.org/abs/1905.04899
23. Wightman, Touvron & Jégou (2021), *ResNet strikes back: An improved training procedure in timm* — https://arxiv.org/abs/2110.00476
24. Thulasidasan et al. (2019), *On Mixup Training: Improved Calibration and Predictive Uncertainty for Deep Neural Networks*, NeurIPS 2019 — https://arxiv.org/abs/1905.11001
25. Foret et al. (2021), *Sharpness-Aware Minimization for Efficiently Improving Generalization* (SAM), ICLR 2021 — https://arxiv.org/abs/2010.01412

## Skill đã dùng

1. **`paper-lookup` (Bước 1):** Xác thực toàn bộ 25 arXiv ID và metadata trực tiếp qua arXiv Atom API (`export.arxiv.org/api/query`).
2. **`read-arxiv-paper` + `huggingface-papers` (Bước 2):** Tải và đọc trực tiếp toàn văn 25 bài báo từ trang HTML ar5iv (`ar5iv.labs.arxiv.org/html/<id>`), đối chiếu từng bảng số liệu gốc (ImageNet, CIFAR, CUB/Cars/Aircraft, ablation BCE/CE và lịch 90–300 epoch).
3. **`literature-review` (Bước 3):** Tổng hợp theo 3 trục (trích xuất, tổng hợp đặc trưng, học nhãn mềm), chỉ rõ khoảng trống bằng chứng trên tập nhỏ 8k train từ đầu và tách bạch sự thật nguồn với suy luận.
4. **`ai-research-explore` (Bước 4):** Xếp hạng 3 cấu hình giả thuyết neo trên `current_research` và Hạng 1 cũ, cân đối kỳ vọng cải thiện, chi phí T4 ước lượng, độ khó tự viết và rủi ro.
5. **`statistical-analysis` (Bước 5):** Thiết kế ma trận ablation 2×2 tách yếu tố Extraction vs Aggregation, giữ chuẩn sàng lọc seed 42 + xác nhận 2 seed 123/777, báo $\bar{\Delta}\pm s_\Delta$, Cohen's $d_z$ và McNemar. Không dùng `autoresearch`, không sửa file khác, không chạy training.

## Kiểm tra độc lập (Claude, 2026-12-17)

Đã tải bản ar5iv của 8 bài và đối chiếu số trong ngữ cảnh bảng gốc (ResNeSt, CBAM, BoTNet, RegNet, iSQRT-COV, mixup, ResNet strikes back, GeM). Chưa kiểm 17 bài còn lại.
- **Khớp nguồn:** ResNeSt Table 1 (79,41 / 80,64 / 81,13; 688,2 → 533,0 img/s); CBAM (24,56 / 23,14 / 22,66); BoTNet (76,8 / 77,0 / 77,7 / 78,3 / 79,1); RegNet (23,2 / 21,4 / 20,6); iSQRT-COV (24,7 → 22,14, bản nén 23,73); mixup Table 1 (ResNet-50 ERM 90 ep 23,5 → 23,3; 200 ep 23,6 → 22,1); ResNet strikes back Table 7 (A3: 78,06 → 77,57 / 77,32 khi thêm stochastic depth 0,05 / 0,1; label smoothing 78,06 → 77,99); Table 6 (CE 79,18 → BCE 79,85).
- **Sai nhãn nhỏ:** bảng GeM mục 2 gán 83,2 cho Paris6k; trong bài gốc 83,2 là Holidays, còn Paris6k là 74,8 (SPoC 61,2 / 79,9 và MAC 62,2 / 78,4 cũng là Oxford5k / Holidays). Số GeM vẫn đúng, chỉ sai tên cột.
- **Là ước lượng, không có trong nguồn:** mọi hệ số thời gian T4 và số dòng code. Đo thật trên RTX 3050 (batch 24, AMP): Hạng 1 cũ (D + ECA + DropPath + Dropout) chậm 1,12×; D 1,08×; ECA 1,02×; DropPath + Dropout 1,01×.
- **Hệ quả cho kế hoạch:** ResNet strikes back Table 7 cho thấy ở lịch 100 epoch, thêm stochastic depth làm giảm top-1. Nên bỏ DropPath khỏi cấu hình ứng viên đầu tiên hoặc chỉ thử 0,05 trong ablation riêng.
