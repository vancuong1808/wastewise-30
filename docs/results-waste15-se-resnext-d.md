# Kiến trúc từ đầu cho bộ 15 nhãn `waste30-v2r3w`: SE-ResNeXt-50-D (32×4d)

> **Kiến trúc chốt: SE-ResNeXt-50-D (32×4d), 25,56M tham số, train từ đầu (không pretrained), cosine 100 epoch, weight decay 0,1, 3 seed (42 / 123 / 777).**
> **Val macro-F1 85,45 ± 0,31 · Test accuracy 85,61 ± 0,22 · Test macro-F1 84,86 ± 0,18** (±: độ lệch chuẩn mẫu qua 3 seed).
> Baseline ResNet-50 cùng công thức, cùng split `66e614e382c1`, trên nhánh `feat/waste15-v2r3w-baselines`: test accuracy 82,27 ± 0,43, test macro-F1 81,24 ± 0,46 (3 seed). Chênh lệch **+3,6 điểm macro-F1** và **+3,3 điểm accuracy**.

Giải thích kiến trúc từng lớp, từng khối, lý thuyết và trích dẫn paper: [`architecture-explained.md`](architecture-explained.md). Dữ liệu và nhãn: [`dataset-v2-report.md`](dataset-v2-report.md), [`../decisions/labels15_vi.csv`](../decisions/labels15_vi.csv). Số liệu thô: [`../results/arch-15c-v2r3w/`](../results/arch-15c-v2r3w/).

---

## 1. Bài toán và dữ liệu

| Mục | Giá trị |
|---|---|
| Bộ dữ liệu | `cunity/waste30-v2r3w` (Kaggle, public), 15 nhãn gộp từ 30 lớp (`decisions/class_groups15.csv`) |
| Số ảnh | 12.709: train 10.335 · val 1.193 · test 1.181 |
| Split | `66e614e382c1`. Val/test là ảnh lõi alistairking cố định (70/15/15 theo lớp × domain, nhóm chống trùng, `SPLIT_SEED=42`); ảnh thêm vào (ảnh web, WaRP, ảnh khôi phục) **chỉ vào train**. Tỷ lệ thực tế gần 81/9/9 là do phần ảnh thêm, không phải quy tắc chia |
| Nhãn | tiếng Anh trong dataset; tên tiếng Việt chỉ để hiển thị (`decisions/labels15_vi.csv`) |
| Ảnh đầu vào | 224×224, ba kênh |
| Test | chia `default` (ảnh studio) và `real_world` (ảnh ngoài đời); chọn mô hình theo val, test chỉ đo một lần ở checkpoint tốt nhất |

## 2. Pipeline huấn luyện (giống nhau cho mọi kiến trúc trong tài liệu này)

| Thành phần | Giá trị |
|---|---|
| Khởi tạo | từ đầu; Kaiming (`fan_out`) cho conv; **zero-init BatchNorm cuối mỗi block** |
| Optimizer | AdamW, `lr = 1e-3`, `weight_decay = 0,1` (0 cho BN/bias) |
| Lịch học | warmup 5 epoch rồi cosine tới epoch 100 |
| Batch / độ chính xác | batch 128, AMP |
| EMA | 0,998 (đánh giá bằng trọng số EMA) |
| Loss | cross-entropy, `label_smoothing = 0,1`, trọng số lớp ∝ 1/√n |
| Tăng cường dữ liệu | `RandomResizedCrop(224, scale 0,6–1,0)`, lật ngang, `TrivialAugmentWide`, `RandomErasing(0,15)`; **không** Mixup/CutMix/SAM |
| Chọn checkpoint | val macro-F1 cao nhất; early stopping `patience = 20` |
| Phần cứng | Colab T4 ×1 (baseline của repo này, SE-ResNeXt-50-D); Kaggle T4 ×2 (SE-ResNet-50-D, ResNeXt-50, Res2Net-50 và baseline trên nhánh `feat/waste15-v2r3w-baselines`) |

Mã: `training/waste30-clean-resnet.ipynb` (sinh bởi `training/make_clean_notebook.py`, nhúng kiến trúc từ `training/arch/`), `training/colab/v2_jobs.py` (job Colab), `training/make_kernels.py` + `training/kernels/v2r3w-*` (kernel Kaggle).

## 3. Kiến trúc chốt (tóm tắt)

`resnext50_32x4d_arch` + cờ `d,se` (`training/arch/__init__.py`, `training/arch/resnet_parts.py`):

- **Stem kiểu ResNet-C:** ba conv 3×3 (32, 32, 64 kênh) thay conv 7×7, rồi max-pool.
- **4 stage, (3, 4, 6, 3) block**, mỗi block là `GroupedBottleneck`: conv 1×1 → **conv 3×3 nhóm (32 nhóm, 4 kênh/nhóm)** → conv 1×1, với **khối SE** (reduction 16) trên nhánh residual trước phép cộng.
- **Shortcut kiểu ResNet-D** khi giảm kích thước: `AvgPool 2×2` rồi conv 1×1 stride 1.
- **Head:** global average pool → `Linear(2048 → 15)`. DropPath/Dropout **tắt**.
- **25.560.863 tham số** (ResNet-50 gốc 23.538.767, SE-ResNet-50-D 26.088.991).

Chi tiết từng lớp, sơ đồ và trích dẫn paper nằm trong [`architecture-explained.md`](architecture-explained.md).

## 4. Kết quả chính

### 4.1 SE-ResNeXt-50-D, từng seed (%)

| Seed | Epoch tốt nhất | Train acc | Val macro-F1 | Test acc | Test macro-F1 | Test `default` acc | Test `real_world` acc | Thời gian (phút) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 58 | 99,75 | 85,10 | 85,35 | 84,69 | 88,87 | 81,69 | 95,0 |
| 123 *(từ log)* | — | — | 85,54 | 85,69 | 84,84 | 88,54 | 82,73 | 99,5 |
| 777 | 83 | 100,00 | 85,71 | 85,77 | 85,05 | 89,70 | 81,69 | 119,6 |
| **Trung bình ± SD** | | | **85,45 ± 0,31** | **85,61 ± 0,22** | **84,86 ± 0,18** | 89,04 | 82,04 | |

Seed 123: bộ điều khiển Colab chết khi đang tải kết quả cuối, nên không có `results.csv` hay file dự đoán; số liệu lấy từ dòng benchmark cuối của log huấn luyện (`results/arch-15c-v2r3w/se-resnext50-d/seed123/NOTE.md`) và chưa được tính lại từ checkpoint.

### 4.2 So sánh các kiến trúc (cùng công thức, bộ v2r3w)

| Mô hình | Tham số | Số seed | Val macro-F1 | Test acc | Test macro-F1 |
|---|---:|:---:|---:|---:|---:|
| ResNet-50 (nhánh `feat/waste15-v2r3w-baselines`) | 23,54M | 3 | 82,01 ± 0,43 | 82,27 ± 0,43 | 81,24 ± 0,46 |
| ResNet-50 (repo này: seed 42, 777) | 23,54M | 2 | 81,82 ± 0,08 | 82,60 ± 1,14 | 81,64 ± 0,91 |
| ResNet-D | 23,56M | 1 | 81,71 | 81,88 | 80,51 |
| SE-ResNet-50 | 26,07M | 1 | 81,18 | 81,54 | 80,90 |
| Res2Net-50 (26w×4s) | 23,68M | 1 | 82,06 | 82,47 | 81,52 |
| ResNeXt-50 (32×4d) | 23,01M | 1 | 82,49 | 84,34 | 83,32 |
| SE-ResNet-50-D | 26,09M | 3 | 84,57 ± 0,94 | 84,31 ± 0,58 | 83,33 ± 0,71 |
| SE-ResNet-50-D + DropPath/Dropout | 26,09M | 1 | 84,89 | 83,83 | 83,04 |
| SE-ResNet-101-D *(từ log)* | ≈47,3M | 1 | 85,10 | 84,08 | 83,69 |
| ResNet-50, Mixup/CutMix + SAM hai pha | 23,54M | 1 | 62,01 | 63,51 | 60,69 |
| **SE-ResNeXt-50-D (chốt)** | **25,56M** | **3** | **85,45 ± 0,31** | **85,61 ± 0,22** | **84,86 ± 0,18** |

Ghi chú: các dòng 1 seed chỉ mang tính tham khảo. Hai baseline ResNet-50 (nhánh kia và repo này) chạy trên phần cứng và notebook khác nhau; seed 42 chênh nhau 1,5 điểm macro-F1 (80,81 so với 82,29), cho thấy mức dao động của chính baseline. SE-ResNet-101-D không có `results.csv` (xem `se-resnet101-d/seed42/NOTE.md`).

### 4.3 Kiểm định ghép cặp (McNemar chính xác, 1.181 ảnh test)

| Seed | So với | Acc SE-ResNeXt-D | Acc đối chứng | Chỉ SE-ResNeXt-D đúng | Chỉ đối chứng đúng | p |
|---:|---|---:|---:|---:|---:|---:|
| 42 | ResNet-50 (repo này) | 85,35 | 83,40 | 65 | 42 | 0,033 |
| 42 | ResNet-50 (nhánh baseline) | 85,35 | 81,88 | 74 | 33 | 9,2e-05 |
| 777 | ResNet-50 (repo này) | 85,77 | 81,80 | 79 | 32 | 9,0e-06 |
| 777 | ResNet-50 (nhánh baseline) | 85,77 | 82,22 | 78 | 36 | 1,0e-04 |

Seed 123 không có file dự đoán nên không kiểm định được. Kiểm định chỉ cho biết khác biệt giữa hai bộ dự đoán trên cùng tập test, không cho biết khoảng tin cậy qua các seed.

### 4.4 Từng lớp: F1 trên test (trung bình seed 42 và 777 của mỗi mô hình)

| Lớp | ResNet-50 | SE-ResNet-50-D | **SE-ResNeXt-50-D** | Δ so với ResNet-50 |
|---|---:|---:|---:|---:|
| tea_bags | 64,66 | 68,01 | **75,17** | **+10,51** |
| cardboard | 80,15 | 87,05 | 87,55 | +7,40 |
| straws_cutlery | 82,19 | 85,71 | 87,32 | +5,13 |
| clothing_shoes | 78,12 | 80,54 | 82,66 | +4,54 |
| plastic_bottles | 78,60 | 80,49 | 82,80 | +4,20 |
| glass_jars | 81,54 | 83,11 | 85,46 | +3,92 |
| plastic_bags | 80,27 | 84,65 | 83,57 | +3,30 |
| paper | 84,53 | 86,37 | 87,04 | +2,51 |
| metal_cans | 82,25 | 83,54 | 84,68 | +2,43 |
| plastic_detergent_bottles | 88,76 | 86,52 | 90,46 | +1,70 |
| food_containers | 86,49 | 86,62 | 88,14 | +1,65 |
| food_waste | 88,28 | 90,35 | 89,36 | +1,08 |
| glass_bottles | 75,41 | 75,49 | 75,67 | +0,26 |
| disposable_cups | 85,74 | 85,57 | 85,71 | −0,03 |
| aerosol_cans | 87,68 | 85,94 | 87,42 | −0,26 |

(Cột SE-ResNet-50-D trung bình 3 seed; hai cột còn lại trung bình hai seed 42 và 777, các seed có file dự đoán. Bảng đầy đủ: `results/arch-15c-v2r3w/per-class-f1.csv`.) Lớp khó nhất vẫn là `tea_bags` và `glass_bottles`.

## 5. Nhận xét

1. **Cải thiện tới từ sự kết hợp.** ResNet-D riêng (80,5) và SE riêng (80,9) không hơn baseline cùng seed 42 (82,3); SE + D cùng lúc cho 83,3 (3 seed), và thêm ResNeXt cho 84,9. Mình chưa chạy từng cặp (D + ResNeXt, SE + ResNeXt) nên không tách được đóng góp riêng của từng thành phần.
2. **SE-ResNeXt-50-D hơn SE-ResNet-50-D khoảng 1,5 điểm macro-F1** với ít tham số hơn (25,56M so với 26,09M), và độ lệch giữa các seed nhỏ (0,18). Dữ liệu 3 seed cho cả hai, nhưng seed 123 của SE-ResNeXt-50-D lấy từ log.
3. **Đi sâu hơn không giúp:** SE-ResNet-101-D (47M tham số, 1 seed) không hơn SE-ResNet-50-D hay SE-ResNeXt-50-D.
4. **Regularizer thêm không giúp:** DropPath 0,1 + Dropout 0,2 làm F1 giảm so với SE-ResNet-50-D (1 seed). Mô hình vẫn overfit: train acc 99,75–100% trong khi test khoảng 85,6%.
5. **Mixup/CutMix + SAM hai pha cho kết quả rất thấp** (test F1 60,7, train acc 73%); mình chưa điều tra nguyên nhân (cấu hình hay tối ưu), nên chỉ ghi nhận là không dùng được trong công thức này.
6. **`tea_bags` cải thiện mạnh nhất** (+10,5 F1) nhưng vẫn là lớp yếu nhất; lớp này chỉ có 264 ảnh train.

## 6. Giới hạn

- Seed 123 của SE-ResNeXt-50-D và toàn bộ SE-ResNet-101-D lấy từ log huấn luyện, chưa tính lại từ checkpoint.
- Phần cứng khác nhau giữa các nhóm mô hình (Colab T4 ×1 hay Kaggle T4 ×2) và các lần chạy không tái lập từng bit; baseline hai nơi chênh nhau cùng seed tới 1,5 điểm.
- Các kiến trúc chỉ-một-seed (ResNet-D, SE, Res2Net, ResNeXt, ResNet-101-D, DropPath/Dropout) chưa có độ lệch giữa seed, nên không dùng để kết luận chắc.
- Test chỉ có 1.181 ảnh (khoảng 79 ảnh/lớp), nên F1 từng lớp dao động nhiều.
- Chưa đo FLOPs và tốc độ suy luận bằng profiler.
- Chưa thử fine-tune từ trọng số pretrained, chưa thử ensemble hay test-time augmentation cho kiến trúc chốt.

## 7. Tái lập

```
# Sinh lại notebook huấn luyện nhúng kiến trúc (chỉ khi sửa training/arch/)
cd training && python make_clean_notebook.py waste30-resnet-baselines.ipynb waste30-clean-resnet.ipynb

# Colab (cần Colab CLI; PC phải bật trong lúc chạy)
python training/colab/v2_jobs.py --job w30-batch-v2r3w-se-rxd-s42      # hoặc s123, s777

# Tổng hợp kết quả
python src/collect_arch_v2r3w.py
python src/summarize_arch_v2r3w.py
```

Các kernel Kaggle tương ứng nằm ở `training/kernels/v2r3w-*` (tạo bằng `training/make_kernels.py --labels 15`).
