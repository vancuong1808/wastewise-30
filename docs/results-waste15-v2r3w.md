# From-Scratch ResNet Baselines on `cunity/waste30-v2r3w` (15 Classes)

> **Main 15-class baseline: ResNet-50, cosine 100 epochs, weight decay 0.1, 3 seeds (`42 / 123 / 777`) — Val macro-F1 `82.01 ± 0.43%`, Test accuracy `82.27 ± 0.43%`, Test macro-F1 `81.24 ± 0.46%` (3-seed Ensemble Test `84.50% Acc / 83.55% Macro-F1`).**
>
> All three models (**ResNet-18**, **ResNet-34**, **ResNet-50**) were trained with the exact **Final baseline** protocol from [`docs/results.md`](results.md) (`baseline-3models-wd01`), adapted only for the 15-label `waste30-v2r3w` dataset. Raw CSVs, per-seed predictions, charts, and merged comparisons live in [`results/baseline-3models-15c-wd01/`](../results/baseline-3models-15c-wd01/).

![Overview: 15-class baseline comparison](../results/baseline-3models-15c-wd01/merged/overview.png)

---

## 1. Protocol & Dataset

| Item | Value |
|---|---|
| Dataset | `cunity/waste30-v2r3w` (`dataset_v2r3w_manifest.csv`, 15 merged labels `label15`) |
| Split | Fixed core val/test + expanded train (`66e614e382c1`): **10,335 train · 1,193 val · 1,181 test** (~81.3% / 9.4% / 9.3%) |
| Models | Hand-written from-scratch `ResNet-18` (11.18M), `ResNet-34` (21.29M), `ResNet-50` (23.54M) with zero-init residual last BN |
| Training seeds | `42`, `123`, `777` |
| Optimiser & Schedule | AdamW, `lr = 1e-3`, `weight_decay = 0.1` (`0.0` on BN/bias), 5-epoch linear warmup + cosine decay to 100 epochs |
| Batch & Precision | `batch_size = 128`, AMP, `EMA = 0.998`, Early Stopping `patience = 20`, no pretrained weights |
| Loss | Cross-entropy with `label_smoothing = 0.1` and `class_weight ∝ 1/√n` (`sqrt_inv`) |
| Augmentation | `RandomResizedCrop(224, scale=(0.6, 1.0))`, `RandomHorizontalFlip`, `TrivialAugmentWide`, `RandomErasing(0.15)` |
| Model selection | Best validation macro-F1; test evaluated once on the selected best checkpoint |
| Hardware | Kaggle `GPU T4 x2` (`~59 min/seed` R18, `~69 min/seed` R34, `~126 min/seed` R50) |

*(Note on ResNet-50 execution: the primary 3-seed Kaggle kernel completed seeds `42` and `123` and saved their full metrics/logits before hitting a Kaggle kernel memory kill at seed `777` epoch 9; seed `777` was rerun cleanly in `training/waste15/waste15_baseline_r50_s777.ipynb` under the exact same split fingerprint `66e614e382c1` and merged into `results/baseline-3models-15c-wd01/r50/`.)*

---

## 2. Three-Model Summary (Mean ± SD over 3 Seeds & 3-Seed Ensemble)

All scores are percentages (%).

| Model | Params | Train Acc | Val Acc | Val Macro-F1 | Test Acc | **Test Macro-F1** | Test `default` | Test `real_world` | **3-Seed Ensemble (Test Acc / F1)** | *Old 30-class Test F1* | *Gain (15c vs 30c)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet-18** | 11.2M | 99.33 ± 0.52 | 80.02 ± 0.05 | 78.97 ± 0.34 | 78.04 ± 0.68 | **76.80 ± 0.89** | 82.56 ± 0.44 | 73.34 ± 1.11 | **79.93 / 78.62** | 69.3 ± 0.4 | +7.50 pp |
| **ResNet-34** | 21.3M | 99.47 ± 0.49 | 81.70 ± 0.49 | 80.74 ± 0.67 | 79.40 ± 1.45 | **78.18 ± 1.56** | 83.50 ± 0.97 | 75.13 ± 1.99 | **80.36 / 79.23** | 71.1 ± 0.5 | +7.08 pp |
| **ResNet-50** | 23.5M | 99.05 ± 0.32 | **83.18 ± 0.46** | **82.01 ± 0.43** | **82.27 ± 0.43** | **81.24 ± 0.46** | **86.05 ± 0.44** | **78.35 ± 1.01** | **84.50 / 83.55** | 73.5 ± 0.6 | **+7.74 pp** |

### Key takeaways
1. **Strict monotonic capacity scaling across every seed**: **ResNet-50 > ResNet-34 > ResNet-18** on validation and test (`+4.44 pp` Test Macro-F1 from R18 → R50, and `+3.06 pp` from R34 → R50).
2. **Tightest variance on ResNet-50**: SD drops to `±0.46 pp` on Test Macro-F1 (vs `±0.89` for R18 and `±1.56` for R34), and **3-seed ensembling adds `+2.23 pp Acc / +2.31 pp F1`** (`84.50% / 83.55%`).
3. **Domain gap narrows on deeper models**: Studio (`default`) vs `real_world` test gap shrinks from `9.22 pp` (R18) and `8.37 pp` (R34) down to **`7.70 pp` on ResNet-50** (`86.05%` vs `78.35%`).
4. **Impact of 15-class consolidation + round-2/WaRP training data**: Every baseline gains **`+7.1 to +7.7 pp` Test Macro-F1** over the 30-class `baseline-3models-wd01` benchmark under the exact same training recipe.

---

## 3. Per-Seed Results (`42 / 123 / 777`)

| Model | Seed | Best Ep / Run | Train Acc | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Test `default` | Test `real_world` | Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 42 | 96 / 100 | 99.75 | 79.97 | 78.69 | 77.39 | 76.01 | 82.06 | 72.54 | 58.9 |
| ResNet-18 | 123 | 84 / 100 | 99.50 | 80.05 | 79.34 | 77.98 | 76.63 | 82.89 | 72.88 | 59.4 |
| ResNet-18 | 777 | 77 / 97 | 98.74 | 80.05 | 78.87 | 78.75 | 77.76 | 82.72 | 74.61 | 57.9 |
| ResNet-34 | 42 | 66 / 86 | 98.91 | 81.14 | 79.98 | 77.73 | 76.39 | 82.39 | 72.88 | 62.6 |
| ResNet-34 | 123 | 88 / 100 | 99.83 | 81.89 | 81.08 | 80.36 | 79.28 | 83.89 | 76.68 | 71.9 |
| ResNet-34 | 777 | 81 / 100 | 99.66 | 82.06 | 81.18 | 80.10 | 78.87 | 84.22 | 75.82 | 73.1 |
| **ResNet-50** | 42 | 77 / 97 | 98.91 | 83.49 | 82.42 | 81.88 | 80.81 | 86.38 | 77.20 | 124.7 |
| **ResNet-50** | 123 | 91 / 100 | 99.41 | 83.40 | 82.05 | 82.73 | 81.72 | 86.21 | 79.10 | 129.0 |
| **ResNet-50** | 777 | 72 / 92 | 98.83 | 82.65 | 81.56 | 82.22 | 81.17 | 85.55 | 78.76 | 122.9 |

---

## 4. Exact McNemar Significance Tests (Test Set, `n = 1,181`)

Full table in [`results/baseline-3models-15c-wd01/merged/comparisons.csv`](../results/baseline-3models-15c-wd01/merged/comparisons.csv).

| Comparison Pair | Seed 42 `p` | Seed 123 `p` | Seed 777 `p` | **3-Seed Ensemble `p`** | Verdict |
|---|---:|---:|---:|---:|---|
| ResNet-18 vs ResNet-34 | `0.7807` | `0.009722` | `0.1523` | `0.6305` | Significant only on seed 123 |
| **ResNet-18 vs ResNet-50** | **`1.47e-05`** | **`3.49e-06`** | **`1.89e-04`** | **`5.45e-07`** | **Highly significant on every seed & ensemble (`p < 0.0002`)** |
| **ResNet-34 vs ResNet-50** | **`8.18e-06`** | **`0.01582`** | **`0.03141`** | **`6.41e-07`** | **Significant on every seed (`p < 0.032`) & ensemble** |

---

## 5. Per-Class Test F1 & Error Analysis (15 Classes)

![Per-class F1 comparison across ResNet-18, 34, 50](../results/baseline-3models-15c-wd01/merged/class-f1-comparison.png)

| Class (`label15`) | Test Support | ResNet-18 F1 | ResNet-34 F1 | **ResNet-50 F1** | Δ (R50 − R18) |
|---|---:|---:|---:|---:|---:|
| `tea_bags` | 47 | 58.54 ± 3.48 | 61.98 ± 3.91 | **65.17 ± 1.47** | +6.64 pp |
| `glass_bottles` | 43 | 70.88 ± 4.33 | 67.23 ± 3.26 | **71.94 ± 3.76** | +1.06 pp |
| `plastic_bottles` | 73 | 76.28 ± 1.12 | 77.49 ± 3.05 | 76.51 ± 3.01 | +0.23 pp |
| `clothing_shoes` | 76 | 70.22 ± 3.49 | 71.16 ± 2.70 | **76.72 ± 0.97** | +6.50 pp |
| `plastic_bags` | 77 | 77.68 ± 1.79 | 74.70 ± 2.29 | **80.45 ± 1.15** | +2.77 pp |
| `straws_cutlery` | 88 | 78.57 ± 0.64 | **81.22 ± 2.12** | 80.46 ± 1.82 | +1.89 pp |
| `metal_cans` | 99 | 80.54 ± 0.76 | **81.96 ± 1.53** | 80.54 ± 0.76 | +0.01 pp |
| `paper` | 109 | 80.23 ± 1.99 | **82.03 ± 2.21** | 82.01 ± 1.56 | +1.78 pp |
| `glass_jars` | 88 | 74.49 ± 0.92 | 76.55 ± 3.15 | **82.75 ± 2.66** | +8.26 pp |
| `cardboard` | 61 | 78.10 ± 0.93 | 79.55 ± 3.08 | **85.37 ± 1.65** | +7.28 pp |
| `plastic_detergent_bottles` | 43 | 81.47 ± 0.89 | **86.55 ± 2.28** | 86.19 ± 1.55 | +4.72 pp |
| `aerosol_cans` | 51 | 77.69 ± 1.35 | 81.73 ± 0.95 | **87.00 ± 1.26** | **+9.31 pp** |
| `food_containers` | 123 | 81.56 ± 0.80 | 83.38 ± 1.12 | **87.17 ± 1.56** | +5.61 pp |
| `disposable_cups` | 80 | 80.49 ± 1.45 | 81.29 ± 1.59 | **87.25 ± 2.71** | +6.75 pp |
| `food_waste` | 123 | 85.26 ± 1.41 | 85.90 ± 0.92 | **89.00 ± 1.36** | +3.74 pp |

### Bottleneck classes & Top confused pairs (ResNet-50, summed over 3 seeds)

![ResNet-50 3-seed normalized confusion matrix](../results/baseline-3models-15c-wd01/r50/confusion-matrix.png)

- **Hardest classes**: `tea_bags` (`65.17%` — smallest train count, small objects easily confused with `food_waste` / `paper`), `glass_bottles` (`71.94%` — transparent material overlap with `plastic_bottles` and `glass_jars`), and `plastic_bottles` (`76.51%`).
- **Biggest ResNet-50 gains over ResNet-18**: `aerosol_cans` (`+9.31 pp`), `glass_jars` (`+8.26 pp`), `cardboard` (`+7.28 pp`), `disposable_cups` (`+6.75 pp`), `tea_bags` (`+6.64 pp`), and `clothing_shoes` (`+6.50 pp`).
- **Top 6 confusions on ResNet-50** (total misclassifications across 3 seeds / avg per seed):
  1. `straws_cutlery → paper`: `26` (`8.7/seed`)
  2. `food_containers → disposable_cups`: `14` (`4.7/seed`)
  3. `metal_cans → paper`: `13` (`4.3/seed`)
  4. `glass_jars → metal_cans`: `13` (`4.3/seed`)
  5. `plastic_bags → plastic_bottles` / `glass_jars → food_containers` / `glass_bottles → plastic_bottles` / `paper → cardboard`: `12` each (`4.0/seed`)

---

## 6. Files & Reproduction

| Path | Content |
|---|---|
| `results/baseline-3models-15c-wd01/r18/` | ResNet-18 3-seed results, histories, predictions, per-class F1, confused pairs, curves & confusion matrix |
| `results/baseline-3models-15c-wd01/r34/` | ResNet-34 3-seed results, histories, predictions, per-class F1, confused pairs, curves & confusion matrix |
| `results/baseline-3models-15c-wd01/r50/` | ResNet-50 3-seed results, predictions, per-class F1, confused pairs, 3-seed confusion matrix & F1 plot |
| `results/baseline-3models-15c-wd01/merged/` | Merged `results.csv`, `summary.csv`, `comparisons.csv` (McNemar), `per-class-comparison.csv`, `overview.png`, `class-f1-comparison.png` |
| `training/waste15/` | Kaggle notebooks (`waste15_baseline_r18.ipynb`, `waste15_baseline_r34.ipynb`, `waste15_baseline_r50.ipynb`, `waste15_baseline_r50_s777.ipynb`) |

*(Raw `.npy` logits are excluded per `.gitignore`; all CSV predictions, metrics, and plots are versioned in git.)*
