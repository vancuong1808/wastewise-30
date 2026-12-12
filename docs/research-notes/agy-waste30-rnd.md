# R&D Report: Custom ResNet-50 Pipeline for Recyclable and Household Waste Classification (Waste-30)

**Date:** 2026-12-11  
**Target Dataset:** Kaggle — *Recyclable and Household Waste Classification* (`alistairking/recyclable-and-household-waste-classification`)  
**Compute Budget:** Kaggle GPU (2× T4 16GB or 1× P100 16GB; ~12h/session limit, 30h/week quota)  
**Primary Objective:** Design a custom pipeline built on a **hand-written ResNet-50** that achieves a clear, statistically verified gain over a plain ResNet-50 baseline across 3+ seeds.

**Prior Context Summary (`docs/codex-session-context.md`):**
- On TrashNet (6 classes, ~2.5k images, trained from scratch, 3 seeds): ResNet-50 + CBAM improved over ResNet-50 by **+3.26 pp** (reaching 82.80% accuracy).
- Res2Net-50 + CBAM regressed by **−1.05 pp** vs. ResNet-50 + CBAM.
- Adding CutMix to Res2Net-50 + CBAM yielded only **+0.35 pp** accuracy (+0.09 pp accuracy / −0.27 pp macro-F1 vs. ResNet-50 + CBAM).
- Conclusion: gains came primarily from CBAM; Res2Net and short-schedule CutMix did not help. Moving to the larger 15k-image, 30-class Waste-30 dataset provides higher statistical power and finer-grained visual challenges.

---

## 1. Dataset Verification & Published Benchmarks on Waste-30

### 1.1 Dataset Structure (Verified via Public Metadata & Model Cards)
- **Source:** [Kaggle — Recyclable and Household Waste Classification](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification) (by Alistair King).
- **Scale & Format:** **15,000 images**, standardized to **256×256 PNG**, evenly distributed across **30 classes** (500 images/class).
- **Subfolder Structure:** Each of the 30 class directories contains two domain subfolders of 250 images each:
  - `default/`: clean, isolated, studio-like images on neutral/plain backgrounds.
  - `real_world/`: cluttered, everyday environment photographs with variable lighting, occlusion, and noisy backgrounds.
- **Verified 30 Classes** (confirmed from [ysfad/openclip-finetune-waste](https://huggingface.co/ysfad/openclip-finetune-waste)):
  `aerosol_cans`, `aluminum_food_cans`, `aluminum_soda_cans`, `cardboard_boxes`, `cardboard_packaging`, `clothing`, `coffee_grounds`, `disposable_plastic_cutlery`, `eggshells`, `food_waste`, `glass_beverage_bottles`, `glass_cosmetic_containers`, `glass_food_jars`, `magazines`, `newspaper`, `office_paper`, `paper_cups`, `plastic_cup_lids`, `plastic_detergent_bottles`, `plastic_food_containers`, `plastic_shopping_bags`, `plastic_soda_bottles`, `plastic_straws`, `plastic_trash_bags`, `plastic_water_bottles`, `shoes`, `steel_food_cans`, `styrofoam_cups`, `styrofoam_food_containers`, `tea_bags`.
- **Verification Note:** Exact file counts, corrupted/grayscale images, and per-subfolder balance must still be asserted programmatically on first Kaggle mount before creating splits (**unverified at file-system level** because Kaggle's archive was not downloaded locally).

### 1.2 Published Papers, Model Cards, and Public Kaggle Notebooks on THIS Dataset

Because this Kaggle dataset is an open data repository rather than a locked competition, there is no single official train/val/test split. Direct numeric results specifically on `alistairking/recyclable-and-household-waste-classification` are relatively sparse in peer-reviewed literature; verified results and unverified community ranges are separated below:

| Source | Model / Setup | Split Used | Reported Metric (30-class) | Status |
|---|---|---|---|---|
| **EcoBin** — R. Senthil Kumar, 2026 ([arXiv:2606.15547](https://arxiv.org/abs/2606.15547)) | Pretrained **EfficientNetV2-S** (Stage-1 base classifier) | Stratified split over 15k images (30 classes, `default` + `real_world`); exact split ratio not in abstract | **87.42%** 30-class test accuracy (96.13% when mapped to 4 disposal pathways) | **Verified** (preprint) |
| **OpenCLIP Finetune** — `ysfad/openclip-finetune-waste` ([HuggingFace](https://huggingface.co/ysfad/openclip-finetune-waste)) | Pretrained **OpenCLIP ViT-B/16** (`laion2b_s34b_b88k`), fine-tuned | Community split (exact seed/leakage check not documented in model card) | **91.33%** validation accuracy | **Verified** (model card; val only, no held-out test reported) |
| **Public Kaggle Notebooks** ([Kaggle Code tab](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification/code)) | Custom shallow CNNs, PyTorch/Keras transfer learning (ResNet-50, MobileNetV2, EfficientNet-B0–B3) | Typically random 60/20/20 or 80/20 splits across combined `default` + `real_world` (rarely deduped or seed-averaged) | **~77%–92%** (shallow CNN / MobileNet / ResNet baselines) up to **~90%–95%** (pretrained EfficientNet/ViT); **individual notebook scores unverified** due to Kaggle JS rendering & lack of standardized test splits | **Unverified** (aggregate community range only) |

**Key Takeaway:** On the 30-class task, even a strong **pretrained EfficientNetV2-S** scores **87.42%** test accuracy (EcoBin) and a **pretrained CLIP ViT-B/16** scores **91.33%** val accuracy—meaning the 30-class problem is **far from saturated** (unlike 6-class TrashNet where pretrained models hit 95%+). Fine-grained confusions (e.g., `aluminum_food_cans` vs. `steel_food_cans`, `plastic_water_bottles` vs. `plastic_soda_bottles`, `cardboard_boxes` vs. `cardboard_packaging`, `styrofoam_cups` vs. `paper_cups`) plus the `default` vs. `real_world` domain shift give substantial headroom for architectural and recipe gains.

---

## 2. Architecture Modifications to ResNet-50

Below are architectural modifications compatible with a **hand-written ResNet-50**, with reported ablation deltas and training setups from primary literature.

### 2.1 ResNet-D (Stem + AvgPool Downsampling)
- **Source:** He et al., *Bag of Tricks for Image Classification with Convolutional Neural Networks*, CVPR 2019 ([arXiv:1812.01187](https://arxiv.org/abs/1812.01187)).
- **Modification:**
  1. **ResNet-B:** Move stride-2 in downsampling bottlenecks from the first `1×1` conv to the `3×3` conv (already default in `torchvision` ResNet-50, verify in hand-written code).
  2. **ResNet-C (Deep Stem):** Replace the `7×7, stride=2` stem conv with three `3×3` convs (`stride=2, 1, 1`, widths `32 → 32 → 64`).
  3. **ResNet-D (Anti-aliased Shortcut):** Replace the `1×1, stride=2` projection shortcut with `AvgPool2d(2, stride=2)` followed by `1×1, stride=1` conv so 3/4 of spatial positions are not dropped.
- **Reported Delta:** On ImageNet-1k (from scratch, 120 epochs): ResNet-50 baseline **75.30%** → ResNet-50-D **77.16%** (**+1.86 pp** total with training setup; standalone architecture tweak delta **+0.95 to +1.00 pp** over baseline ResNet-50-B).
- **Cost:** Virtually identical parameters (~25.6M), ~11–15% more FLOPs, only ~3% slower throughput.
- **Relevance to Waste-30:** High. Preserves fine texture and edge cues (labels, seams, material specularities) at early downsampling stages.

### 2.2 Multi-Scale Feature Fusion (Stage 2 / 3 / 4)
- **Sources:**
  - Ma, Li, & Zhang (2022), *An Improved ResNet-50 for Garbage Image Classification* ([Hrčak 281668](https://hrcak.srce.hr/en/281668); abstract verified in prior session `docs/waste-datasets-next-models.md`, full PDF unverified): on TrashNet, ResNet-50 **84.46%** → +attention & downsampling fix **88.40%** (+3.94 pp) → +horizontal/vertical multi-scale fusion **92.08%** (**+3.68 pp** from fusion alone; +7.62 pp total).
  - Li et al. (2025), *Enhanced ResNet-50 for garbage classification: Feature fusion and depth-separable convolutions*, PLOS ONE ([doi:10.1371/journal.pone.0317999](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0317999)): TrashNet from scratch (250 epochs, 224px) **84.52% → 94.13%** (+9.61 pp) using multi-branch stem + redundancy-weighted feature fusion + DSC + weighted focal loss. **Caveat:** uses 8:2 train/val reported as test and averages last 10 epochs; incomplete single-component ablations.
- **Clean Hand-Written Design:** Extract features from **Stage 2** (`C3`, 512 ch), **Stage 3** (`C4`, 1024 ch), and **Stage 4** (`C5`, 2048 ch) → project each with `1×1 Conv + BN + ReLU` to common width `D` (e.g., `D=512`) → apply spatial pooling (GAP or GeM) per stage → fuse via **learnable softmax-normalized weights** `w_2, w_3, w_4` (or concatenation `[512×3 = 1536]`) → linear classifier.
- **Why It Helps on Waste-30:** Material classes (`styrofoam` vs. `paper`, `aluminum` vs. `steel`, `glass` vs. `clear plastic`) rely heavily on mid-level surface texture (Stage 2/3) in addition to high-level object shape (Stage 4).
- **Cost:** Low (~1.8M extra params for `1×1` projections, <5% FLOPs overhead).

### 2.3 Attention Modules: CBAM vs. ECA-Net vs. Coordinate Attention (CA)
| Module | Mechanism | Extra Params (ResNet-50) | Reported Delta on ImageNet-1k (Scratch, ResNet-50) | Notes for Waste-30 |
|---|---|---|---|---|
| **CBAM** ([arXiv:1807.06521](https://arxiv.org/abs/1807.06521)) | Sequential Channel (GAP+GMP → bottleneck MLP) + Spatial (`7×7` conv) | ~2.53M | **+1.5% to +1.9%** Top-1 (75.44% → 77.34% in paper) | Already proved **+3.26 pp** on TrashNet in your prior runs; moderate param overhead. |
| **ECA-Net** ([arXiv:1910.03151](https://arxiv.org/abs/1910.03151)) | Local cross-channel 1D conv (adaptive kernel `k`), **no dimensionality reduction** | **~80 params** | **+2.28%** Top-1 (75.20% → 77.48% in paper; beats SE and CBAM) | **Best gain-to-parameter ratio.** No bottleneck MLP avoids overfitting at 15k images. |
| **Coordinate Attention (CA)** ([arXiv:2103.02907](https://arxiv.org/abs/2103.02907)) | Factorized 1D horizontal + vertical pooling → preserves `(x, y)` spatial coordinates in channel weights | ~0.3M–0.6M (with reduction `r=32`) | Originally benchmarked on MobileNetV2 (+0.8%–2.0%); **ResNet-50 ImageNet delta not directly reported in original paper (unverified)** | Strong inductive bias for `real_world` cluttered backgrounds where locating the foreground waste item matters. |

**Recommendation:** Test **ECA** (almost zero parameters, strongest ImageNet ResNet-50 ablation) or **Coordinate Attention** (retains spatial localization for `real_world` clutter) head-to-head against **CBAM** (your existing proven baseline). Do **not** stack multiple attention blocks blindly.

### 2.4 Pooling Heads: GeM Pooling & Attention Pooling
- **GeM (Generalized Mean) Pooling** — Radenović et al., TPAMI 2018 ([arXiv:1711.02512](https://arxiv.org/abs/1711.02512)); Berman et al., *MultiGrain*, 2019 ([arXiv:1902.05509](https://arxiv.org/abs/1902.05509)):
  - Formula: $\text{GeM}(x) = \left(\frac{1}{|S|}\sum_{s \in S} \text{clamp}(x_s, \epsilon)^p\right)^{1/p}$ with learnable $p$ (initialized at $p=3.0$).
  - Interpolates smoothly between GAP ($p=1$) and GMP ($p \to \infty$), focusing on discriminative foreground regions rather than diluting them with `real_world` background clutter.
  - **Reported Delta:** In *MultiGrain* (ResNet-50, ImageNet, scratch), GeM + margin/augmentation recipe reaches 79.4% Top-1; in fine-grained / retrieval ablations, replacing GAP with learnable GeM typically yields **+0.5% to +2.5%** (larger on cluttered/fine-grained tasks, modest on centered ImageNet).
  - **Cost:** **1 scalar parameter** (or `C` parameters if per-channel), negligible compute.
- **Multi-Head Attention Pooling (`AttentionPool2d`)** — Radford et al., CLIP, 2021 ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)):
  - Replaces final GAP with a single multi-head self-attention layer where the global mean feature queries the `7×7` (or `8×8`) spatial grid with 2D positional embeddings.
  - **Reported Delta:** Used in CLIP-ResNet50; standalone supervised ImageNet ablation vs. GAP is not isolated in Radford et al. (**standalone supervised delta unverified**). Adds ~16.8M parameters for `2048`-dim QKV projections—**too heavy for 15k images from scratch** unless projected down to `D=512` first (~1.0M params).
  - **Lightweight Alternative:** Single-head gated spatial attention pooling (`Conv1x1(D→1) + Softmax` over `H×W`) adds only `D` parameters and pairs cleanly with multi-scale Stage 2/3/4 fusion.

---

## 3. Training Recipe Components (What Matters at ~15k Images)

Modern ResNet-50 recipes demonstrate that training improvements alone add **+4.3 to +4.7 pp** on ImageNet without changing a single layer:
- **ResNet Strikes Back** — Wightman et al., 2021 ([arXiv:2110.00476](https://arxiv.org/abs/2110.00476)): ResNet-50 **76.1% → 80.4%** (+4.3 pp) via RandAugment + Mixup/CutMix + BCE loss + LAMB + Cosine LR + Repeated Augmentation (600 epochs).
- **TorchVision Modern Recipe** — Vryniotis, 2021 ([PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/)): ResNet-50 **76.13% → 80.86%** (+4.73 pp), with exact step-by-step deltas below.

| Component | Measured ImageNet ResNet-50 Delta | Primary Source | Verdict for Waste-30 (~15k images, 100–200 epochs) |
|---|---|---|---|
| **Cosine LR + Linear Warmup** | **+0.36 pp** (TorchVision); **+0.75 pp** (Bag of Tricks: 77.16 → 77.91) | [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/), [arXiv:1812.01187](https://arxiv.org/abs/1812.01187) | **MUST-HAVE.** Zero cost, stabilizes early training and improves final convergence. |
| **TrivialAugmentWide** | **+0.31 pp** (matches/beats RandAugment with 0 hyperparams to tune) | [arXiv:2103.10158](https://arxiv.org/abs/2103.10158), [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) | **MUST-HAVE.** At 15k images, parameter-free diversity prevents overfitting without risking over-distortion from untuned RandAugment `(N, M)`. |
| **Random Erasing** (`p=0.1–0.25`) | **+0.19 pp** on ImageNet; larger on small/occluded datasets | [arXiv:1708.04896](https://arxiv.org/abs/1708.04896), [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) | **HIGH VALUE.** Directly simulates occlusion/clutter in `real_world` waste images and stacks orthogonally with TrivialAugment. |
| **Label Smoothing** (`ε=0.1`) | **+0.32 pp** (TorchVision); **+0.43 pp** (Bag of Tricks: 77.91 → 78.34) | [arXiv:1812.01187](https://arxiv.org/abs/1812.01187), [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) | **HIGH VALUE.** Reduces overconfidence on visually ambiguous pairs (`aluminum` vs. `steel` cans, `plastic_water` vs. `soda` bottles). |
| **Weight Decay Tuning** (0 decay on BN/bias) | **+0.53 pp** (TorchVision: 79.51 → 80.04) | [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) | **MUST-HAVE.** Excluding BatchNorm scales and biases from weight decay is standard best practice with zero cost. |
| **Model EMA** (decay `0.995–0.999` adjusted for steps) | **+0.25 pp** (TorchVision: 80.20 → 80.45) | [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/) | **HIGH VALUE.** Smooths noisy mini-batch updates (~180 steps/epoch at BS=64 on 12k train images). **Important:** Use `decay ≈ 0.995` (not `0.9999`, which lags too far behind when total steps < 30k). |
| **Mixup / CutMix** (+ optional BCE loss) | **+0.12 pp** (Mixup) + **+0.28 pp** (CutMix) at 600 epochs; **+0.81 pp** (Bag of Tricks Mixup) | [arXiv:1710.09412](https://arxiv.org/abs/1710.09412), [arXiv:1905.04899](https://arxiv.org/abs/1905.04899), [arXiv:2110.00476](https://arxiv.org/abs/2110.00476) | **CONDITIONAL (Careful!).** In your prior 25-epoch TrashNet runs, CutMix hurt macro-F1 because heavy mixing requires **≥100–200 epochs** to converge. On Waste-30 (15k, 120–150 epochs), test mild **Mixup (`α=0.2`, `p=0.5`)** rather than aggressive CutMix, or disable in final 10–15 epochs. |
| **Optimizer: AdamW vs. SGD+Momentum vs. LAMB** | LAMB ([arXiv:1904.00962](https://arxiv.org/abs/1904.00962)) shines at BS ≥ 2048; AdamW ([arXiv:1711.05101](https://arxiv.org/abs/1711.05101)) converges faster on small/medium datasets; SGD+Nesterov often generalizes +0.3–0.5 pp better on CNNs at long schedules | [arXiv:2110.00476](https://arxiv.org/abs/2110.00476) | **USE AdamW (`lr=1e-3, wd=0.05` scratch; `lr=3e-4` pretrained) OR SGD (`lr=0.1, momentum=0.9, wd=1e-4`).** Skip LAMB—your Kaggle batch size (64–128) is too small for LAMB to help. |
| **Progressive Resizing & FixRes** | EfficientNetV2 progressive resizing ([arXiv:2104.00298](https://arxiv.org/abs/2104.00298)) cuts training time ~1.5–2×; FixRes ([arXiv:1906.06423](https://arxiv.org/abs/1906.06423)) + val resize tuning adds **+0.16 to +0.38 pp** | [arXiv:2104.00298](https://arxiv.org/abs/2104.00298), [arXiv:1906.06423](https://arxiv.org/abs/1906.06423) | **MODERATE VALUE.** Native images are 256×256. Training at 160→224 (or 192→256) saves Kaggle GPU hours; evaluating at 256 (vs. train crop 224) captures FixRes gains cheaply. |
| **Focal Loss / Class-Balanced Loss** | Designed for severe class imbalance (1:100+ in detection / long-tail) | [arXiv:1708.02002](https://arxiv.org/abs/1708.02002), [arXiv:1901.05555](https://arxiv.org/abs/1901.05555) | **SKIP BY DEFAULT.** Waste-30 is **perfectly balanced** (500/class). Class-Balanced Loss degenerates to standard CE when counts are equal. Focal Loss (`γ=2`) can underperform CE + Label Smoothing on balanced datasets; only consider if post-deduplication creates >2:1 imbalance. |

**Critical Scientific Rule for Fair Attribution:** Upgrade the training recipe **equally for BOTH** the plain ResNet-50 baseline and your custom ResNet-50 so you can separate **recipe gain** (`Baseline_old → Baseline_strong`) from **pure architectural gain** (`Baseline_strong → Custom_ResNet50`).

---

## 4. Data Handling, Leakage Prevention & Evaluation Protocol

### 4.1 Deduplication & Near-Duplicate Leakage Check (Mandatory Step 0)
- **Why:** Web-scraped / aggregated vision datasets frequently contain exact duplicates, re-encoded copies, or near-duplicate crops of the same physical object. Barz & Denzler (2020, [arXiv:1902.00423](https://arxiv.org/abs/1902.00423)) showed that ~3–10% near-duplicate overlap between train and test inflates accuracy artificially and masks true generalization.
- **Concrete Pipeline (runs in <2 min on Kaggle CPU/GPU):**
  1. **Exact duplicates:** Compute SHA-256 hash per file; drop exact duplicates within the same class, flag any cross-class exact duplicates.
  2. **Near-duplicates:** Compute perceptual hash (`imagehash.phash`, Hamming distance ≤ 6) **and/or** frozen ImageNet-ResNet50 / DINOv2 cosine similarity (> 0.96).
  3. **Group-aware splitting:** Form connected components (clusters) of near-duplicates and assign **entire clusters** to the same split (`StratifiedGroupKFold` / grouped stratified split) so no near-duplicate pair crosses train/val/test. Log exact cluster counts in a manifest CSV.

### 4.2 Split Strategy (`default` vs. `real_world`)
- **Primary Benchmark (In-Distribution, Stratified by `class × domain`):**
  - Split **70% train (10,500) / 15% val (2,250) / 15% test (2,250)**, stratified jointly on `(class_id, domain)` (60 strata of 250 images each) while respecting near-duplicate groups.
  - **Always report 3 slices on the held-out test set:**
    1. **Overall** (2,250 images) — Accuracy & Macro-F1
    2. **`default` slice** (1,125 images)
    3. **`real_world` slice** (1,125 images) — this is where spatial attention, GeM, and multi-scale fusion should show the largest margin over plain ResNet-50.
- **Secondary Stress Test (Cross-Domain Generalization: `default → real_world`):**
  - On your **final winning model vs. plain ResNet-50 only** (1 extra run, not full ablation), train on `default` (7,500 images, 85/15 train/val) and evaluate zero-shot on `real_world` (7,500 images). This tests true robustness to background clutter and lighting shift—a strong differentiator in a research report.

### 4.3 Image Resolution & Test-Time Augmentation (TTA)
- **Resolution:** Native images are **256×256 PNG**.
  - **Train:** `RandomResizedCrop(224, scale=(0.6, 1.0))` (note: avoid overly aggressive `scale=(0.08, 1.0)` on cluttered `real_world` waste photos, which frequently crops pure background without the waste object!).
  - **Val/Test:** Resize to `256` and center-crop `224` (or evaluate directly at `256×256` to leverage FixRes scaling; [arXiv:1906.06423](https://arxiv.org/abs/1906.06423)).
- **TTA (Test-Time Augmentation):**
  - Shanmugam et al., ICCV 2021 ([arXiv:2011.11156](https://arxiv.org/abs/2011.11156)) show standard averaging TTA adds **+1% to +3%** on ResNets across ImageNet/fine-grained datasets, though naive averaging can flip some correct predictions.
  - **Recommendation:** Report **single-crop accuracy** as the primary metric for all ablations (clean comparison), and report **lightweight 2-view/5-view TTA** (original + horizontal flip, or 5-crop/multi-scale) as an optional final inference-only boost on the test set for both baseline and custom model.

---

## 5. Pretrained ImageNet vs. From Scratch at 15k Images

This is the single most important strategic decision for your goal (*"a custom pipeline built on a hand-written ResNet-50 that improves CLEARLY over a plain ResNet-50 baseline"*).

### 5.1 Expected Accuracy Ranges on Waste-30 (30 classes, ~10.5k train images)
*(Ranges estimated from EcoBin [arXiv:2606.15547](https://arxiv.org/abs/2606.15547), OpenCLIP HF card, TrashNet scratch baselines in `docs/codex-session-context.md`, and transfer-learning literature [arXiv:1805.08974](https://arxiv.org/abs/1805.08974), [arXiv:1811.08883](https://arxiv.org/abs/1811.08883); exact Waste-30 scratch ResNet-50 numbers are **unverified** until run.)*

| Regime | Plain ResNet-50 (Expected) | Custom ResNet-50 + Strong Recipe (Expected) | Typical Architectural Delta |
|---|---|---|---|
| **From Scratch** (120–150 epochs, modern recipe) | **~72% – 80%** | **~77% – 85%** | **+2.5 to +5.5 pp** (highly visible) |
| **ImageNet-1k Pretrained** (30–50 epochs fine-tune) | **~86% – 90%** | **~87.5% – 92%** | **+0.5 to +2.0 pp** (compressed) |

### 5.2 How Pretraining Affects Visibility of Architectural Gains
1. **Why Scratch Makes Architectural Gains Much Clearer:**
   - At 10.5k training images from scratch, ResNet-50 has no ImageNet prior; inductive biases that preserve spatial detail (**ResNet-D**), aggregate multi-scale texture (**Stage 2/3/4 fusion**), and suppress `real_world` clutter (**ECA/CA + GeM**) directly determine feature quality and regularly yield **+3 to +5 pp** improvements.
   - Fits your **hand-written ResNet-50** naturally—every architectural modification is trained end-to-end with zero weight-mismatch issues.
   - Matches Kornblith et al. ([arXiv:1805.08974](https://arxiv.org/abs/1805.08974)) and He et al. ([arXiv:1811.08883](https://arxiv.org/abs/1811.08883)): with sufficient epochs and strong regularization, scratch models are scientifically clean benchmarks for architectural comparison.
2. **The Trap with Pretrained ImageNet-1k on Modified ResNet-50:**
   - Standard `torchvision` ResNet-50 weights **cannot** be loaded cleanly into a modified `3×3×3` ResNet-D stem or modified shortcut paths (you would have to randomly initialize the stem/shortcuts, which *hurts* fine-tuning unless using `timm`'s `resnet50d` pretrained weights—which breaks the "hand-written ResNet-50" fair comparison if baseline uses standard ResNet-50 weights).
   - High baseline accuracy (~87–90%) compresses error headroom, making a +1.0 pp improvement harder to prove statistically significant at 3 seeds.
   - Inserting randomly initialized attention blocks inside a pretrained backbone can disrupt pretrained activations unless residual-gated with **zero-initialized output scales** (`γ = 0`).

### 5.3 Strategic Recommendation
- **Primary Track (Recommended): Train From Scratch** on identical splits with a modern recipe (120 epochs, AMP, cosine LR + warmup, TrivialAugment + Random Erasing, label smoothing, EMA). This guarantees 100% fair attribution of every architectural change on your hand-written ResNet-50 and maximizes signal-to-noise ratio.
- **Optional Bonus Validation (1 Run at End):** Fine-tune a pretrained baseline ResNet-50 vs. pretrained ResNet-50 + your **head-only / zero-init-gated** modifications (Multi-Scale Stage 2/3/4 Fusion + GeM + zero-init ECA) for 30 epochs to verify whether the architectural gain transfers to the pretrained regime as well.

---

## 6. Statistical Protocol for Rigorous Proof

Relying on a single seed or uncalibrated 3-seed means is insufficient when deltas are 1–3 pp. Grounded in **Raschka (2018)** ([arXiv:1811.12808](https://arxiv.org/abs/1811.12808)) and **Bouthillier et al. (MLSys 2021)** ([arXiv:2103.03098](https://arxiv.org/abs/2103.03098)):

1. **Number of Seeds:**
   - **Screening ablations:** **3 paired seeds** (`42, 123, 777`) on the **exact same stratified+grouped split**. (Low cost, catches ≥2 pp gains and regressions cleanly.)
   - **Final Hero Comparison** (Plain ResNet-50 vs. Best Custom ResNet-50): **5 paired seeds** (`42, 123, 777, 2024, 2025`). Why 5? With $n=3$ seeds ($df=2$), the two-tailed 95% $t$-critical value is $t_{0.975, 2} = 4.303$, making a paired $t$-test almost impossible to pass unless variance is tiny. At $n=5$ ($df=4$), $t_{0.975, 4} = 2.776$—cutting CI width by ~45% for only 2 extra runs.
2. **Paired Comparison & Metrics:**
   - Always compute **per-seed paired differences**: $\Delta_s = \text{Metric}(\text{Custom}_s) - \text{Metric}(\text{Baseline}_s)$ for both **Top-1 Accuracy** and **Macro-F1** (overall, `default`, and `real_world`).
   - Report `mean ± std` across seeds AND `mean Δ [95% t-CI]`.
3. **Per-Image Statistical Tests (Save Test Predictions CSV per Seed!):**
   - **McNemar's Test** (exact binomial or continuity-corrected $\chi^2$, [arXiv:1811.12808](https://arxiv.org/abs/1811.12808)): On the $N=2,250$ held-out test set, construct the $2\times 2$ contingency table of concordant/discordant predictions between Baseline and Custom (per seed, and on seed-ensemble probabilities). Tests whether the probability of `Custom right & Baseline wrong` significantly exceeds `Baseline right & Custom wrong` ($p < 0.01$).
   - **Paired Non-Parametric Bootstrap (10,000 resamples):** Resample the $N=2,250$ test indices with replacement, compute $\Delta\text{Acc}$ and $\Delta\text{Macro-F1}$ on each resample, and report the **95% percentile bootstrap CI**. Works directly for Macro-F1 (unlike McNemar, which only tests accuracy).
   - **Decision Criterion for "Clear Improvement":**
     1. Positive $\Delta$ on **every single seed** (e.g., 5/5 wins),
     2. Mean $\Delta \ge +2.0\text{ pp}$ (scratch) on both Accuracy and Macro-F1,
     3. 95% paired bootstrap CI excludes 0 on each seed AND McNemar $p < 0.01$.

---

## 7. Ranked Table of Candidate Changes

Ranked by **expected gain per unit risk/compute** for a hand-written ResNet-50 trained from scratch on Waste-30 (~15k images):

| Rank | Candidate Change | Category | Expected Gain (Scratch) | Expected Gain (Pretrained) | Compute / Param Cost | Evidence Strength | Recommendation |
|---|---|---|---|---|---|---|---|
| **1** | **Modern Training Recipe** (Cosine LR+warmup, TrivialAugment, Random Erasing, Label Smoothing `0.1`, zero-WD on norm/bias, EMA `0.995`) | Recipe | **+4.0 to +7.0 pp** (over basic SGD/StepLR) | +1.0 to +2.5 pp | Negligible (~5% step overhead for aug/EMA) | **Very Strong** ([arXiv:2110.00476](https://arxiv.org/abs/2110.00476), [PyTorch Blog](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/)) | **Apply to BOTH baseline and custom** to build a rock-solid baseline. |
| **2** | **ResNet-D** (`3×3×3` stem + `AvgPool2d` shortcut downsample) | Arch | **+1.0 to +2.0 pp** | N/A (breaks standard weights unless `timm` resnet50d) | ~0M params, ~3% slower | **Very Strong** ([arXiv:1812.01187](https://arxiv.org/abs/1812.01187)) | **Core Arch #1.** Clean, canonical, high ROI. |
| **3** | **Multi-Scale Feature Fusion (Stage 2/3/4)** (`1×1` proj → pool → learnable weighted fusion / concat) | Arch | **+1.5 to +3.0 pp** | +0.5 to +1.5 pp | ~1.8M params, <5% FLOPs | **Strong** (TrashNet: [Hrčak 281668](https://hrcak.srce.hr/en/281668), [PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0317999)) | **Core Arch #2.** Directly targets material texture + object shape. |
| **4** | **ECA-Net** (or **Coordinate Attention**) vs. **CBAM** | Arch | **+1.5 to +3.0 pp** | +0.3 to +1.0 pp (if zero-init gated) | ECA: **80 params**; CA: ~0.4M; CBAM: ~2.5M | **Very Strong** ([arXiv:1910.03151](https://arxiv.org/abs/1910.03151), [arXiv:1807.06521](https://arxiv.org/abs/1807.06521), your TrashNet +3.26 pp) | **Core Arch #3.** Test ECA vs. CA (and CBAM reference). |
| **5** | **GeM Pooling** (learnable $p$, init `3.0`, applied to Stage 2/3/4 heads) | Arch | **+0.5 to +1.5 pp** (higher on `real_world` slice) | +0.3 to +0.8 pp | **1–3 scalar params**, ~0% FLOPs | **Strong** ([arXiv:1711.02512](https://arxiv.org/abs/1711.02512), [arXiv:1902.05509](https://arxiv.org/abs/1902.05509)) | **Core Arch #4.** Nearly free; pairs naturally with multi-scale fusion. |
| **6** | **TTA (2-view HFlip / 5-view Multi-Scale)** | Inference | **+0.5 to +1.5 pp** | +0.3 to +1.0 pp | 0 train cost; 2×–5× inference | **Strong** ([arXiv:2011.11156](https://arxiv.org/abs/2011.11156)) | **Optional final eval bonus** (report alongside single-crop). |
| **7** | **Mild Mixup (`α=0.2, p=0.5`)** (skip CutMix initially) | Recipe | **+0.3 to +1.0 pp** (only at ≥120 epochs) | +0.2 to +0.5 pp | ~0% compute | **Moderate** (needs long schedule; CutMix failed in prior 25-ep run) | **Secondary test** after core arch is locked. |
| **8** | **Lightweight Attention Pooling Head** (`D=512` gated spatial attn) | Arch | **+0.3 to +1.0 pp** | +0.2 to +0.6 pp | Low (~0.5K–1M params) | **Moderate** (unverified standalone on ResNet-50) | **Optional** only if GeM saturates. |
| **9** | **Focal Loss / Class-Balanced Loss** | Recipe | **−0.5 to +0.3 pp** (balanced data) | −0.3 to +0.2 pp | 0% compute | **Weak for balanced data** ([arXiv:1708.02002](https://arxiv.org/abs/1708.02002), [arXiv:1901.05555](https://arxiv.org/abs/1901.05555)) | **Skip** unless post-dedupe imbalance > 2:1. |

---

## 8. Recommended Ablation Plan Fitting Kaggle GPU Quota

### 8.1 Runtime Budget Estimate on Kaggle
- **Dataset Size:** ~10,500 train images, 224×224, `batch_size = 128` (64 per GPU on **T4 ×2** with `DataParallel` / `DDP` + `torch.amp.autocast('cuda', dtype=torch.float16)` + `channels_last`).
- **Speed Estimate:** ~82 iterations/epoch → **~7–10 seconds/epoch** on T4 ×2 (or ~14–18 s/epoch on P100).
- **120-Epoch Run Time:** **~15–20 minutes per seed** (~0.33h/seed; **~1.0 hour for 3 seeds**).
- **Weekly Quota:** 30h/week → entire ablation study + 5-seed final proof + cross-domain test fits comfortably in **~10–14 GPU-hours** (<50% of one week's quota, and every stage fits inside a single 12h session).

### 8.2 Phased Execution Plan (With Stop/Go Gates)

#### Phase 0: Data Audit & Immutable Split Manifest (~15 min, CPU/GPU)
- Verify exact image count, dimensions, color modes, and `default` / `real_world` counts.
- Run SHA-256 + `phash` (Hamming ≤ 6) deduplication; cluster near-duplicates.
- Generate and freeze `splits_waste30_v1.csv` (70/15/15 stratified by `class × domain`, grouped by near-duplicate cluster). Save to Kaggle dataset/output so **every experiment uses the exact same split**.

#### Phase 1: Strong Baseline Lock-In (~1.5 GPU-hours, 3 seeds: `42, 123, 777`)
- **Run B0 (Plain ResNet-50 + Strong Recipe):** Hand-written ResNet-50, 120 epochs, `AdamW(lr=1e-3, wd=0.05)` with zero-WD on BN/bias, 5-epoch linear warmup + Cosine LR, `RandomResizedCrop(224, scale=(0.6, 1.0))`, `TrivialAugmentWide`, `RandomErasing(p=0.15)`, `LabelSmoothing=0.1`, `EMA(decay=0.995)`, AMP fp16.
- **Check:** Verify learning curves have converged (if val accuracy is still rising steeply at epoch 120, extend to 150 epochs before proceeding). Log Overall, `default`, and `real_world` Accuracy & Macro-F1 + per-image predictions CSV.

#### Phase 2: Modular Architecture Ablation (~5.0 GPU-hours, 3 seeds each on identical split)
Each variant uses the **exact same B0 training recipe**:

| ID | Architecture | Purpose | Est. Time (3 seeds) |
|---|---|---|---|
| **A1** | `ResNet-50-D` (`3×3×3` stem + `AvgPool` downsample) | Isolate ResNet-D gain | ~1.0h |
| **A2** | `ResNet-50-D` + **Multi-Scale Fusion (Stage 2/3/4)** + **GeM** | Test texture/shape fusion + GeM | ~1.0h |
| **A3a** | `ResNet-50-D` + **ECA** (in every bottleneck) | Test ultra-light channel attention | ~1.0h |
| **A3b** | `ResNet-50-D` + **Coordinate Attention** (or **CBAM**) | Test spatial+channel attention (esp. on `real_world`) | ~1.0h |
| **A4** | **Full Custom:** `ResNet-50-D` + Best Attention (`A3a` or `A3b`) + **Multi-Scale Fusion (Stage 2/3/4)** + **GeM** | Test synergy of combined architecture | ~1.0h |

- **Stop/Go Gate:** Keep only components that show positive mean paired $\Delta$ across 3 seeds (and do not regress `real_world` Macro-F1). Drop any module with $\Delta < +0.2\text{ pp}$ to keep the architecture clean and defensible.

#### Phase 3: Recipe Polish & Final 5-Seed Proof (~3.5 GPU-hours)
1. **Optional Mild Mixup Check (1h, 3 seeds on A4):** Test `Mixup(α=0.2, p=0.5)` on A4; keep only if it improves paired Macro-F1 cleanly.
2. **5-Seed Final Proof (1.5h):** Add 2 more seeds (`2024, 2025`) to **B0 (Plain ResNet-50)** and **A4 (Best Custom ResNet-50)** → complete **5-seed paired comparison**.
3. **Evaluation & Stats:**
   - Compute 5-seed `mean ± std`, paired $\Delta$ + 95% $t$-CI, per-seed & pooled **paired bootstrap 95% CI** (10,000 resamples), and **McNemar's test** ($p$-value) for Overall, `default`, and `real_world`.
   - Evaluate 2-view/5-view **TTA** on both B0 and A4 test sets.
4. **Cross-Domain Stress Test (`default → real_world`, ~1.0h, 3 seeds):** Train B0 vs. A4 on `default` only and evaluate on `real_world` to quantify domain-shift robustness.

### 8.3 Standardized Outputs per Run (Matching Existing Repo Convention)
- `results.csv` (per-seed accuracy, macro-F1, `default`/`real_world` slices, `delta_accuracy_pp`, `delta_macro_f1_pp`, params, FLOPs, latency, train time)
- `predictions_test_seed{s}.csv` (`image_id`, `domain`, `y_true`, `y_pred`, `probs...` — required for McNemar & paired bootstrap)
- `summary.csv`, `per_class.csv`, `history.csv`, confusion matrix, and best EMA checkpoint.

---

## References (Verified URLs)
1. Kaggle Dataset — Alistair King, *Recyclable and Household Waste Classification*: https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification
2. R. Senthil Kumar (2026), *EcoBin: A Two-Stage Deep Convolutional Neural Network for Contamination-Aware Waste Classification*: https://arxiv.org/abs/2606.15547
3. `ysfad/openclip-finetune-waste` (Hugging Face Model Card): https://huggingface.co/ysfad/openclip-finetune-waste
4. He et al. (2019), *Bag of Tricks for Image Classification with Convolutional Neural Networks*: https://arxiv.org/abs/1812.01187
5. Wightman, Touvron, & Jégou (2021), *ResNet strikes back: An improved training procedure in timm*: https://arxiv.org/abs/2110.00476
6. Vryniotis (2021), *How to Train State-Of-The-Art Models Using TorchVision's Latest Primitives*: https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/
7. Woo et al. (2018), *CBAM: Convolutional Block Attention Module*: https://arxiv.org/abs/1807.06521
8. Wang et al. (2020), *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*: https://arxiv.org/abs/1910.03151
9. Hou, Zhou, & Feng (2021), *Coordinate Attention for Efficient Mobile Network Design*: https://arxiv.org/abs/2103.02907
10. Radenović, Tolias, & Chum (2018), *Fine-tuning CNN Image Retrieval with No Human Annotation* (GeM Pooling): https://arxiv.org/abs/1711.02512
11. Berman et al. (2019), *MultiGrain: a unified image embedding for classes and instances*: https://arxiv.org/abs/1902.05509
12. Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP `AttentionPool2d`): https://arxiv.org/abs/2103.00020
13. Ma, Li, & Zhang (2022), *An Improved ResNet-50 for Garbage Image Classification*: https://hrcak.srce.hr/en/281668
14. Li et al. (2025), *Enhanced ResNet-50 for garbage classification: Feature fusion and depth-separable convolutions*, PLOS ONE: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0317999
15. Müller & Hutter (2021), *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation*: https://arxiv.org/abs/2103.10158
16. Cubuk et al. (2020), *RandAugment: Practical automated data augmentation with a reduced search space*: https://arxiv.org/abs/1909.13719
17. Zhong et al. (2020), *Random Erasing Data Augmentation*: https://arxiv.org/abs/1708.04896
18. Zhang et al. (2018), *mixup: Beyond Empirical Risk Minimization*: https://arxiv.org/abs/1710.09412
19. Yun et al. (2019), *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*: https://arxiv.org/abs/1905.04899
20. Loshchilov & Hutter (2019), *Decoupled Weight Decay Regularization* (AdamW): https://arxiv.org/abs/1711.05101
21. You et al. (2020), *Large Batch Optimization for Deep Learning: Training BERT in 76 minutes* (LAMB): https://arxiv.org/abs/1904.00962
22. Tan & Le (2021), *EfficientNetV2: Smaller Models and Faster Training*: https://arxiv.org/abs/2104.00298
23. Touvron et al. (2019), *Fixing the train-test resolution discrepancy* (FixRes): https://arxiv.org/abs/1906.06423
24. Lin et al. (2017), *Focal Loss for Dense Object Detection*: https://arxiv.org/abs/1708.02002
25. Cui et al. (2019), *Class-Balanced Loss Based on Effective Number of Samples*: https://arxiv.org/abs/1901.05555
26. Barz & Denzler (2020), *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*: https://arxiv.org/abs/1902.00423
27. Shanmugam et al. (2021), *Better Aggregation in Test-Time Augmentation*: https://arxiv.org/abs/2011.11156
28. Kornblith, Shlens, & Le (2019), *Do Better ImageNet Models Transfer Better?*: https://arxiv.org/abs/1805.08974
29. He, Girshick, & Dollár (2019), *Rethinking ImageNet Pre-training*: https://arxiv.org/abs/1811.08883
30. Raschka (2018), *Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning*: https://arxiv.org/abs/1811.12808
31. Bouthillier et al. (2021), *Accounting for Variance in Machine Learning Benchmarks*: https://arxiv.org/abs/2103.03098
