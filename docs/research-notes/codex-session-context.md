# Context handoff từ phiên Codex (24–27/11/2026)

Nguồn: `~/.codex/sessions/2026/11/24/rollout-2026-11-24T10-59-49-01a20bb5-bb94-74e3-ae1c-2c27ae62612c.jsonl`

## Hành trình
1. Research paper CNNtention (CNN + attention, gốc dùng CIFAR-10) → `docs/cnntention-research.md`. Bỏ CIFAR-10.
2. Chọn TrashNet (6 lớp, ~2.5k ảnh, test 378 ảnh) + SVHN. Notebook Kaggle riêng từng dataset, train song song GPU T4 x2.
3. Tự build from scratch: BasicBlock, Bottleneck, SE, CBAM (CBAM đặt trước phép cộng shortcut trong mỗi block). 3 seed (42/123/777), cùng split.
4. Res2Net-50 (Bottle2neck 26w×4s) + CBAM, và bản thêm CutMix. 25 epoch × 3 seed, train from scratch.
5. Tìm pipeline mạnh hơn + dataset >10k ảnh → `docs/waste-datasets-next-models.md`. Chốt dataset **Recyclable and Household Waste Classification** (Kaggle, alistairking, ~15k ảnh, 30 lớp).

## Kết quả đã có
| Thí nghiệm | Kết quả |
|---|---|
| Small CNN vs CNN+CBAM vs ResNet-18 (seed 42) | TrashNet 71.43 / 76.19 / 79.63; SVHN 91.23 / 92.17 / 95.41 |
| ResNet-18 / +SE / +CBAM (mean 3 seed) TrashNet | 80.95 / 81.13 / **82.19** (+1.23 acc, +1.44 macro-F1) |
| Same, SVHN | 95.34 / **95.50** / 95.45 (CBAM +0.10, không ổn định giữa seed) |
| TrashNet ResNet-50 → +CBAM | **+3.26 điểm** |
| Res2Net-50+CBAM vs ResNet-50+CBAM | **−1.05 điểm** |
| +CutMix vào Res2Net-50+CBAM | +0.35; full config chỉ hơn ResNet50+CBAM 0.09 acc, macro-F1 −0.27 |

Kết luận: cải thiện chủ yếu đến từ CBAM; Res2Net & CutMix không giúp rõ. User thấy mức tăng "không đáng kể" → muốn pipeline custom cải thiện mạnh hơn.

## Hướng cải tiến đã research (chưa triển khai)
1. **Improved ResNet-50** (Ma et al. 2022, hrcak.srce.hr/en/281668): attention + sửa downsampling + fusion đa tỉ lệ. TrashNet 84.46 → 88.40 → 92.08.
2. **ResNet-50 + weighted fusion (3×3/5×5/7×7 ở stem, α/β/γ học được) + depthwise separable conv + weighted focal loss** (PLOS ONE 2025, 10.1371/journal.pone.0317999): 84.52 → 94.13, nhưng protocol val/test không rõ.
3. Pretrained ConvNeXt + ensemble (TrashBox: ResNet50 85.9, ConvNeXtL 94.9, ensemble 95.8) — lợi ích chủ yếu từ backbone/transfer.

Pipeline đề xuất: ResNet50 → feature stage 2/3/4 → conv1×1 + pool → weighted fusion → classifier. Ablation: ResNet50 → +CBAM → +fusion → +fusion+CBAM, cùng split, 3 seed.

## Notebook hiện có (`notebooks/`)
trashnet-cnntention, svhn-cnntention, trashnet-svhn-cnntention, trashnet-res2net-cbam, trashnet-res2net-cbam-cutmix.
Output chuẩn: results.csv (delta_accuracy_pp, delta_macro_f1_pp theo seed), summary.csv, history.csv, per-class.csv, learning curves, confusion matrix, checkpoint.

## Bước tiếp theo
Pipeline custom ResNet cho Recyclable and Household Waste Classification (30 lớp) trên Kaggle (Add Input → alistairking).
