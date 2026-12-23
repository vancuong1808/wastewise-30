# From-scratch ResNet baselines on WasteWise-30

All numbers are percentages unless noted. Raw files are in [`results/`](../results/).

> **Main baseline for every comparison: ResNet-50, cosine 100 epochs, weight decay 0.1, 3 seeds: val macro-F1 75.3 ± 0.5, test macro-F1 73.5 ± 0.6** (section "Final baseline"). The same recipe was run on ResNet-18 and 34. The earlier 80-epoch tables and the weight-decay-0.05 ResNet-50 runs are the model-selection step and the matched control for the architecture runs; a change counts as an improvement only against the baseline with the same recipe and seeds.

## Protocol

| Item | Value |
|---|---|
| Data | `full` = core + external + stylized + worn + restored |
| Split | 70/15/15 of core images, stratified by class × domain, grouped; `SPLIT_SEED=42`; fingerprint `66e614e382c1` |
| Images | train 8,071 · val 1,193 · test 1,181 (train-only images go to train only) |
| Training seeds | 42, 123, 777 |
| Optimiser | AdamW, lr 1e-3, weight decay 0.05; 5-epoch warmup, then cosine |
| Loss | cross-entropy, label smoothing 0.1, class weights ∝ 1/√n |
| Augmentation | RandomResizedCrop 224, horizontal flip, TrivialAugmentWide, RandomErasing 0.15 |
| Other | EMA, AMP, no pretrained weights |
| Selection | best validation macro-F1; test is for reporting only |
| Budget | ResNet-50 baseline: 100 epochs (provisional, see below). Three-model comparison: 80 epochs, early stop with patience 20 |

Early stopping was added after the runs below. The longest wait for a new best in those nine runs was 10 epochs, so patience 20 would not have changed them.

## Baselines, 80 epochs (mean ± std of 3 seeds)

| | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---:|---:|---:|
| Train accuracy | 97.9 ± 0.9 | 98.2 ± 0.3 | 97.5 ± 1.1 |
| Val accuracy | 71.4 ± 0.3 | 72.5 ± 0.5 | **75.0 ± 0.4** |
| Val macro-F1 | 69.5 ± 0.4 | 69.9 ± 0.5 | **73.0 ± 0.5** |
| Test accuracy | 70.5 ± 0.8 | 71.0 ± 0.1 | **73.3 ± 0.7** |
| Test macro-F1 | 69.0 ± 0.9 | 69.5 ± 0.1 | **71.9 ± 0.9** |
| Test accuracy, `default` | 74.5 | 75.6 | 77.2 |
| Test accuracy, `real_world` | 66.3 | 66.2 | 69.3 |
| Parameters | 11.2M | 21.3M | 23.6M |
| Minutes per seed (Kaggle T4) | 38 | 49 | 85 |

McNemar p-values on test (seeds 42 / 123 / 777):

| Pair | p |
|---|---|
| ResNet-18 vs ResNet-34 | 0.93 / 0.16 / 0.77 |
| ResNet-18 vs ResNet-50 | 0.16 / 0.0003 / 0.0013 |
| ResNet-34 vs ResNet-50 | 0.11 / 0.021 / 0.006 |

ResNet-50 was picked from this comparison on validation macro-F1, and all later experiments use ResNet-50 only. ResNet-18 and ResNet-34 were not run at 100 epochs or with the training variants below. Rule for calling a change an improvement: about +2 points of macro-F1 and a win on every seed, chosen on validation.

## Baseline: ResNet-50, 100 epochs (3 seeds)

Same recipe as above with a 100-epoch cosine schedule (5-epoch warmup), no Mixup/CutMix, no SAM, no early stop. Seeds 42, 123 and 777, same split fingerprint and recipe.

| ResNet-50 | Seed | Val macro-F1 | Test accuracy | Test macro-F1 | Train accuracy | Best epoch |
|---|---|---:|---:|---:|---:|---:|
| 80 epochs | 42 | 73.0 | 72.6 | 71.0 | 96.2 | 61 |
| 80 epochs | 123 | 72.5 | 73.3 | 71.9 | 98.0 | 80 |
| **100 epochs** | 42 | **75.3** | **75.3** | **73.7** | 98.8 | 73 |
| **100 epochs** | 123 | **74.4** | **75.0** | **73.2** | 98.8 | 79 |
| **100 epochs** | 777 | **75.1** | **74.9** | **73.4** | 98.8 | 77 |

On the same two seeds, 20 more epochs add about +2.1 val macro-F1 and +2.0 test macro-F1. The 100-epoch mean over three seeds is 74.9 val macro-F1, 75.1 test accuracy and **73.41 ± 0.23 test macro-F1**. This weight-decay-0.05 set is the matched control for the architecture runs (they used the same recipe); the main baseline is the weight-decay-0.1 set in "Final baseline". Learning curves for train, val and test: `results/upgrade-resnet50/cosine100-seed42-123/learning-curves.png`.

## Final baseline (decision, 2026-12-19)

**Main baseline for every comparison: ResNet-50, cosine 100 epochs, weight decay 0.1, 3 seeds (42 / 123 / 777): val macro-F1 75.3 ± 0.5, test accuracy 75.0, test macro-F1 73.5 ± 0.6.** ResNet-18 and ResNet-34 were run with exactly the same recipe, so the three-model table below uses one protocol. The earlier ResNet-50 set with weight decay 0.05 (test macro-F1 73.41 ± 0.23) is the same within seed noise; it is kept as the matched control for the architecture runs, which were launched with weight decay 0.05 (see "Baseline: ResNet-50, 100 epochs").

Recipe (all three models): AdamW lr 1e-3, weight decay 0.1 (none on BatchNorm and bias), 5-epoch warmup then cosine to 100 epochs, label smoothing 0.1, class weights proportional to 1/sqrt(n), EMA 0.998, AMP, batch 128, early stop patience 20, no Mixup/CutMix/SAM, data `full`, selection by val macro-F1, test for reporting only.

| Model | Params | Val macro-F1 | Test accuracy | Test macro-F1 | Train accuracy | Best epochs |
|---|---:|---:|---:|---:|---:|---|
| ResNet-18 | 11.2M | 70.8 ± 1.1 | 70.8 | 69.3 ± 0.4 | 99.5 | 76 / 95 / 77 |
| ResNet-34 | 21.3M | 71.0 ± 0.4 | 72.7 | 71.1 ± 0.5 | 99.5 | 82 / 95 / 67 |
| **ResNet-50 (main baseline)** | 23.6M | **75.3 ± 0.5** | **75.0** | **73.5 ± 0.6** | 99.1 | 78 / 85 / 74 |

Per seed 42 / 123 / 777, test macro-F1: ResNet-18 69.5 / 69.5 / 68.8, ResNet-34 71.5 / 71.2 / 70.5, ResNet-50 74.2 / 73.4 / 73.0. ResNet-50 > ResNet-34 > ResNet-18 on every seed. All models reach about 99% train accuracy, so none is limited by capacity (see `error-analysis.md`). Early stop patience 20 never changes the result: on the ResNet-50 weight-decay-0.05 runs it would stop at epochs 93 / 99 / 97, after the best epochs 73 / 79 / 77. Runs were done on Colab T4; files in `results/baseline-3models-wd01/<r18|r34|r50>/`.

## Training variants tried on ResNet-50 (no improvement)

All use the same data, split and recipe, and select the best epoch on validation.

| Variant | Seeds | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---:|---:|
| Mixup/CutMix (50/50) + SAM in the last 20 epochs, 100 epochs | 42 / 123 / 777 | 73.4 / 74.1 / 73.0 | 74.9 / 74.2 / 74.8 | 73.4 / 72.3 / 73.1 |
| Cosine 100 epochs, the baseline above | 42 / 123 | 75.3 / 74.4 | 75.3 / 75.0 | 73.7 / 73.2 |
| Two phases, peak lr 3e-4 | 42 / 123 / 777 | 67.1 / 68.0 / 66.4 | 67.6 / 68.5 / 68.2 | 66.5 / 66.7 / 66.8 |
| Two phases, lr from a range test (1e-4) | 42 | 60.6 | 60.7 | 58.6 |
| Mixup/CutMix + SAM, 80 epochs | 42 | 71.5 | 72.6 | 70.5 |

- **Mixup/CutMix + SAM.** Against the 100-epoch baseline on the same two seeds it is lower by 1.1 val macro-F1 and 0.6 test macro-F1. The gain over the 80-epoch baseline came from the extra epochs, not from the method. It does lower train accuracy (96 vs 99), but not the test result.
- **Two phases.** Exactly how the run goes (80 epochs in total, ResNet-50, data `full`):
  1. **Phase 1, epochs 1-20.** AdamW lr 1e-3 with 5-epoch warmup and cosine decay to 0 at epoch 20, SAM (rho 0.05) on every step, EMA 0.998, same augmentation and loss as the baseline.
  2. **Checkpoint taken.** The saved checkpoint is the EMA model with the best val macro-F1. In every run that is **epoch 20**, the last epoch of phase 1, because val macro-F1 was still rising at every epoch (the model had not converged).
  3. **Phase 2, epochs 21-80 (60 epochs).** Load those epoch-20 EMA weights, create a new AdamW, a new EMA (starting from the loaded weights) and a new grad scaler (the optimiser state of phase 1 is not stored in checkpoints), no SAM. One-cycle lr: 3.2e-5 at epoch 21, rising to the peak **3e-4 at epoch 38** (30% of the phase), then cosine decay to 3e-7 at epoch 80. The final checkpoint is the best val macro-F1 over all 80 epochs.

| Seed | Phase-1 best epoch | Phase-1 val F1 (loaded) | Phase-1 train acc | Val F1 at epoch 21 | Best epoch overall | Final val F1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 20 | 47.6 | 58.6 | 48.5 | 78 | 67.1 |
| 123 | 20 | 48.6 | 57.3 | 48.3 | 76 | 68.0 |
| 777 | 20 | 48.0 | 56.8 | 48.7 | 76 | 66.4 |

  The first phase ends at about 48 val macro-F1, so the second phase is close to training from scratch at a lower peak lr (3e-4 against 1e-3), and val macro-F1 is still rising at epoch 80. It is 7 to 8 points below the baseline on val and 6 to 7 on test macro-F1 for all three seeds. Only two peak lrs were tried: 3e-4 (fixed) and 1e-4 (the first attempt, seed 42 only: a 2-epoch lr range test from 1e-6 to 1e-2 on the loaded model picked 1e-4, the lowest value allowed; same phase 1, best epoch 20 at 47.4, final 60.6 at epoch 71).
- Two kernels were killed by Kaggle after about 5 hours (`Kernel died`, no Python error). Their unfinished seed-777 checkpoints are not used. The seed-777 results come from separate reruns.

Loss flatness of the three 80-epoch ResNet-50 checkpoints (`training/probe_flatness.py`, five filter-normalised random directions, val loss at α = 0 / 0.1 / 0.25 / 0.5 / 1.0): seed 42 0.90 / 1.06 / 1.57 / 2.96 / 6.04, seed 123 0.90 / 1.26 / 2.06 / 3.56 / 7.97, seed 777 0.90 / 1.10 / 1.70 / 3.03 / 6.44. Seed 123 is sharpest and still scores as well as the others, so with three points sharpness does not predict the result. BatchNorm statistics are not recomputed, so the numbers compare checkpoints under the same probe only. Not run on the new checkpoints. Files: `results/flatness-resnet50/`.

## Reference: 20 epochs (2-epoch warmup)

| | ResNet-18 | ResNet-34 | ResNet-50 |
|---|---:|---:|---:|
| Train accuracy | 56.0 | 57.2 | 60.4 |
| Val macro-F1 | 45.7 | 46.5 | 50.1 |
| Test accuracy | 48.9 | 49.6 | 52.5 |
| Test macro-F1 | 46.5 | 47.0 | 50.0 |

The best epoch was 19 or 20 in every run, so the models had not converged. This budget was dropped.

## Data ablation (ResNet-18, 80 epochs, 1 seed)

| Train set | Images | Val macro-F1 | Test accuracy |
|---|---:|---:|---:|
| core | 5,592 | 67.1 | 68.2 |
| + external | 7,707 | 69.2 | 69.9 |
| + stylized | 7,858 | 69.2 | 70.1 |
| + worn, restored (`full`) | 8,071 | 69.3 | 70.4 |

External images help by about 2 points. The effect of the small groups is within noise. One seed only.

## Is the limit the model or the data?

Current reading: **mostly too little data for training from scratch**, not a lack of model capacity. This is an inference from the points below; it has not been tested directly.

- **Capacity is sufficient.** Every model reaches 97–98% on train and 70–73% on test. Doubling the parameters (ResNet-18 → 50) adds about 3 points.
- **Core images matter more than the total.** Across the 30 classes, ResNet-50 test F1 correlates with the number of core train images (r ≈ 0.56) and not with the total number of train images (r ≈ −0.05). Adding 2,116 external images, about a quarter of the train set, adds only about 2 points. This is a correlation: classes that lost many images in cleaning may also be harder.
- **The errors are shared.** 56% of test images are right in all nine runs and 15% are wrong in all nine.
- **Some classes are close to each other.** The largest confusions are cardboard packaging ↔ cardboard boxes, plastic cup lids ↔ food containers, steel ↔ aluminium food cans, soda ↔ water bottles, and paper ↔ styrofoam cups. The hardest classes are cardboard packaging (F1 0.54), office paper (0.57) and plastic soda bottles (0.58).

Not yet checked:

- A pretrained ResNet-18 on the same split (diagnostic only). A high score would mean the data and labels can support much more; a score near 73% would point at the dataset.
- A data-fraction curve (train on 25/50/75/100%).
- A manual look at the images that every run gets wrong, for ambiguous or wrong labels.

Architecture work (ResNet-D, SE/ECA, DropPath) should be trained with the 100-epoch recipe above and three seeds, so that the difference comes from the architecture only. Zero-init of the last BatchNorm in each block is already in the baseline.

## 15-label benchmark (`waste30-v2r3w`)

From 2026-12-20 the project moved to a 15-label problem (30 classes merged, `decisions/class_groups15.csv`) on `cunity/waste30-v2r3w` (10,335 train / 1,193 val / 1,181 test, same frozen val/test split `66e614e382c1`). With the same recipe (cosine 100 epochs, weight decay 0.1, 3 seeds) the chosen architecture **SE-ResNeXt-50-D (32x4d)** reaches **test accuracy 85.61 ± 0.22, test macro-F1 84.86 ± 0.18**, against 82.27 ± 0.43 / 81.24 ± 0.46 for the ResNet-50 baseline on the same split. Details, all architectures tried, McNemar tests and per-class F1: [`results-waste15-se-resnext-d.md`](results-waste15-se-resnext-d.md); raw files: `results/arch-15c-v2r3w/`.

## Files

| Path | Content |
|---|---|
| `results/benchmark-80ep/<model>/` | notebook as run, log, metrics, histories, predictions, charts |
| `results/benchmark-80ep/merged/` | three-model tables and charts |
| `results/benchmark-20ep/` | the same for the 20-epoch runs |
| `results/ablation-80ep/` | data ablation |
| `results/upgrade-resnet50/<run>/` | ResNet-50 100-epoch baseline and the training variants: metrics, histories, predictions, charts, logs |
| `results/flatness-resnet50/` | loss flatness probe |
| `results/shared/` | files identical in every run: `split.csv`, data and augmentation previews, near-duplicate report |

The notebooks were pulled from Kaggle without cell outputs; the outputs are the log, CSV and PNG files next to them. Model checkpoints (`.pt`) are not in git. Folders with `twophase-seed42-123` or `mix-sam100-seed42-123` also hold the history of the killed seed-777 run; use the `seed777` folders for that seed.
