# From-scratch ResNet baselines on WasteWise-30

All numbers are percentages unless noted. Raw files are in [`results/`](../results/).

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
| Budget | 80 epochs, early stop with patience 20 |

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

**The baseline to beat is ResNet-50.** Proposed rule for calling a change an improvement: about +2 points of macro-F1 and a win on all three seeds, chosen on validation.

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

Architecture work (ResNet-D, SE/ECA, zero-init residual, DropPath) and recipe work (Mixup/CutMix) should be reported separately, with the same recipe applied to the baseline.

## Files

| Path | Content |
|---|---|
| `results/benchmark-80ep/<model>/` | notebook as run, log, metrics, histories, predictions, charts |
| `results/benchmark-80ep/merged/` | three-model tables and charts |
| `results/benchmark-20ep/` | the same for the 20-epoch runs |
| `results/ablation-80ep/` | data ablation |
| `results/shared/` | files identical in every run: `split.csv`, data and augmentation previews, near-duplicate report |

The notebooks were pulled from Kaggle without cell outputs; the outputs are the log, CSV and PNG files next to them. Model checkpoints (`.pt`) are not in git.
