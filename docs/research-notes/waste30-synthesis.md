# Waste-30: tổng hợp R&D (Claude review báo cáo agy)

Nguồn chi tiết: `agy-waste30-rnd.md` (Gemini, pane agy). File này ghi kết luận đã kiểm chứng và các chỗ sửa.

## Đã kiểm chứng
- Dataset: 30 lớp × 500 ảnh (250 `default` + 250 `real_world`), 256×256, cân bằng.
- EcoBin (arXiv 2606.15547): EfficientNetV2-S pretrained, **87,42%** test 30 lớp. Đã mở trang arXiv và khớp.
- `ysfad/openclip-finetune-waste`: CLIP ViT-B/16 fine-tune, **91,33% val**, split 70/10/20. Đã đọc model card trên HF.
- Kết luận: bài toán 30 lớp chưa bão hòa, còn nhiều chỗ cho cải tiến.

## Sửa lại báo cáo agy
1. "ResNet-50+CBAM đạt 82,80% trên TrashNet": không có trong lịch sử. Chỉ có +3,26 điểm; 82,19% là của ResNet-18+CBAM.
2. **Ước tính thời gian quá lạc quan.** Agy ghi 7–10 s/epoch và 15–20 phút/seed. Thực tế ResNet-50 AMP trên T4×2 kèm decode PNG + TrivialAugment bằng 4 vCPU của Kaggle khoảng 25–40 s/epoch, tức **~50–80 phút cho 120 epoch/seed**. Kế hoạch đủ (6 cấu hình × 3 seed + 5-seed final + cross-domain) ≈ 25–30 GPU-giờ, chạm quota tuần.
   → Giảm: nạp toàn bộ ảnh vào RAM dạng uint8 (15k×256²×3 ≈ 2,9 GB), augment trên GPU, `channels_last`; screening 80 epoch, chỉ hero run dùng 120 epoch.
3. Mức tăng kỳ vọng khi train từ đầu (+2,5–5,5 điểm) là **ước đoán**, chưa có nguồn đo trên dataset này.

## Pipeline đề xuất (chốt)
- **Data:** SHA-256 + pHash để loại trùng/gần trùng → split nhóm theo cụm trùng, stratify theo (lớp × domain), tỉ lệ 70/15/15, cố định trong `splits_waste30_v1.csv`. Luôn báo cáo 3 lát: overall / default / real_world.
- **Recipe chung (baseline và custom giống hệt):** AdamW + warmup 5 epoch + cosine, không weight decay cho BN/bias, RandomResizedCrop(224, scale 0.6–1), TrivialAugmentWide, RandomErasing 0.15, label smoothing 0.1, EMA 0.995, AMP. Không dùng focal loss (data cân bằng). Mixup nhẹ chỉ thử ở cuối.
- **Custom ResNet-50 (tự viết):** ResNet-D (deep stem + avg-pool shortcut) → attention trong bottleneck (ECA vs CBAM vs Coordinate Attention) → fusion stage 2/3/4 + GeM.
- **Ablation:** B0 baseline → A1 +ResNet-D → A2 +fusion+GeM → A3 +attention (ECA/CA/CBAM) → A4 full. 3 seed để sàng lọc, 5 seed cho B0 vs A4.
- **Stress test:** train `default` → test `real_world` cho B0 vs A4. Đây là nơi khoảng cách dễ lộ rõ nhất.
- **Thống kê:** paired Δ theo seed + 95% t-CI, McNemar và paired bootstrap trên prediction CSV.
- **"Rõ rệt"** = thắng 5/5 seed, Δ ≥ 2 điểm cả accuracy và macro-F1, CI không chứa 0.
