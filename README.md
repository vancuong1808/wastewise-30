# WasteWise-30

**A cleaned, leak-free dataset and curation pipeline for 30-class household waste classification.**

WasteWise-30 turns Kaggle's [Recyclable and Household Waste Classification](https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification) (alistairking, 15,000 images) into a dataset you can benchmark on. The original release is balanced at 500 images per class, but:
- 4,668 of its images are copies;
- 748 images are filed under two classes at once;
- about 1,600 images do not show the labelled object, or show it only in drawings or banners, or on people.

This repo removes those problems, documents every decision, and adds reviewed, licence-checked images that are used for training only.

![class composition](docs/report/class-composition.png)

| | Images | Use |
|---|---:|---|
| Core (alistairking `default` + `real_world` after cleaning) | 7,966 | train / val / test |
| External photos (RealWaste, TrashBox, TACO, Open Images, Wikimedia Commons, clothing CC0, …) | 2,116 | train only |
| Restored alistairking: `stylized` 153, `worn` 181 garment crops, `restored` 32 | 366 | train only |
| **Total** | **10,448** | 30 classes |

The final dataset is on Kaggle as `cunity/waste30-clean` (private). Inside it:
- `manifest.csv`, with one row per image: path, label, domain, group_id, split_policy, source, licence;
- the images;
- the `report/` folder with the charts and tables.

## Baseline results

Hand-written ResNets trained from scratch, 80 epochs, mean of 3 seeds. ResNet-50 was chosen from this comparison and is the only model used afterwards:

| Model | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| ResNet-18 | 69.5 | 70.5 | 69.0 |
| ResNet-34 | 69.9 | 71.0 | 69.5 |
| **ResNet-50** | **73.0** | **73.3** | **71.9** |

**Main baseline for every comparison: ResNet-50, cosine 100 epochs, weight decay 0.1, 3 seeds (42 / 123 / 777): val macro-F1 75.3 ± 0.5, test macro-F1 73.5 ± 0.6.** ResNet-18 and ResNet-34 use the same recipe (test macro-F1 69.3 ± 0.4 and 71.1 ± 0.5). Mixup/CutMix + SAM and a two-phase schedule were tried on ResNet-50 and did not beat it; of the architecture variants, only ResNet-D shows a clear gain so far (one seed).

Protocol, ablation, training variants and analysis: [`docs/results.md`](docs/results.md). New to the project: start with [`docs/project-guide.md`](docs/project-guide.md); current status: [`docs/progress.md`](docs/progress.md).

![train val test](results/benchmark-80ep/merged/overview.png)

## 15-label problem (v2r3w) and chosen architecture

The project now also targets a 15-label problem on `cunity/waste30-v2r3w` (12,709 images, frozen val/test, train-only extras). With the same from-scratch recipe (cosine 100 epochs, weight decay 0.1, 3 seeds) the chosen **SE-ResNeXt-50-D (32x4d, 25.6M parameters)** gets **test accuracy 85.6 ± 0.2 and test macro-F1 84.9 ± 0.2**, versus 82.3 ± 0.4 / 81.2 ± 0.5 for the ResNet-50 baseline. Results and comparison of every architecture tried: [`docs/results-waste15-se-resnext-d.md`](docs/results-waste15-se-resnext-d.md). Block-by-block explanation from ResNet-18 to the final network, with paper citations: [`docs/architecture-explained.md`](docs/architecture-explained.md).

## Pipeline

One notebook runs everything: [`pipeline/waste30-data-pipeline.ipynb`](pipeline/waste30-data-pipeline.ipynb). The same code is split into modules in `src/` for deployment.

| Step | What it does | Code |
|---|---|---|
| 1 | Clean alistairking: pixel-exact, near and flipped duplicates (CLIP ViT-L/14 + pixel correlation), confident-learning label errors, zero-shot checks for absent, off-topic and graphic images, then visual review | `src/clean_waste30.py` |
| 2 | External train-only images: per-image licence check, leak check against all 15,000 raw images, review of every image, class balancing | `src/collect_external.py`, `ingest_external.py`, `review_external.py`, `balance_external.py` |
| 3 | Restore images that were dropped but show a clear object with the right label (train only) | `decisions/restore_trainonly.csv` |
| 4 | Crop garments out of people photos, with faces removed (SegFormer human parsing) | `src/crop_worn.py` |
| 5 | Package the dataset | `src/build_train_manifest.py` |
| 6 | Charts, tables and the dataset card | `src/report_dataset.py` |
| 7 | Publish to Kaggle | `kaggle datasets version -p data/final/waste30-clean -r zip -m "..."` |

![cleaning outcome](docs/report/cleaning-outcome.png)

**Split policy.** Only core images may be in validation or test. The training code splits them 70/15/15, stratified by class × domain and grouped by `group_id`. Train-only images join the training set unless they are linked to a val/test image. Augmentation happens in the training loop; the dataset stores no augmented copies.

## Layout

```
pipeline/    waste30-data-pipeline.ipynb: the whole pipeline in one notebook
src/         the same steps as Python modules (for deployment)
decisions/   every human/agent review decision (versioned in git)
docs/        method, external-data report, WasteNet v3 audit, review rules, report charts
             research-notes/: model R&D notes (baselines, related work)
training/    Kaggle training notebook (waste30-clean-resnet.ipynb), the script that generates it,
             and merge_benchmark.py
results/     metrics, charts, logs and notebooks of the ablation and baseline runs
data/        (not in git) raw/ · clean/ · external/ · wastenet-v3/ · worn_crops/ · final/waste30-clean/
```

## Running

- Environment: a Python env with CUDA torch, open_clip, transformers, scikit-learn, pandas and Pillow.
  - Locally this is `E:/cnntention-data/clean-env`, registered as the Jupyter kernel **Python (cnntention clean-env)**.
  - Model weights are cached in `HF_HOME` (`E:/cnntention-data/hf-cache`).
- Paths are relative to the project root, so the folder can live anywhere.
- Data: put the raw dataset at `data/raw/images/images/<class>/<default|real_world>/*.png`.
- Run: open the notebook from `pipeline/` and turn steps on with the `RUN` flags.
  - By default only steps 5–6 run. They rebuild `data/final/waste30-clean` from the saved decisions, and the result is byte-identical.
- Steps 1–4 need a GPU and manual review.
  - Step 2 also needs the network.
  - Review rules: [`docs/review-rules.md`](docs/review-rules.md).

## Training

```
cd training
python make_clean_notebook.py waste30-resnet-baselines.ipynb waste30-clean-resnet.ipynb
```

Run the notebook on Kaggle (T4) with the `cunity/waste30-clean` dataset attached. One run trains one model on three seeds; set it in the `MODELS` line. The generator defaults to 80 epochs; the 100-epoch baseline sets `EPOCHS = 100` and `PATIENCE = 100`. `WASTE30_SCHEDULE`, `WASTE30_SAM` and `WASTE30_MIX` switch on the variants that did not help. Put the downloaded `resnet18/`, `resnet34/`, `resnet50/` output folders in one directory, then:

```
python training/merge_benchmark.py <directory>
```

## Documentation

- [`docs/results.md`](docs/results.md): baseline results, data ablation, model-or-data analysis
- [`docs/results-waste15-se-resnext-d.md`](docs/results-waste15-se-resnext-d.md): 15-label results and the chosen SE-ResNeXt-50-D
- [`docs/architecture-explained.md`](docs/architecture-explained.md): architectures explained from ResNet-18 to SE-ResNeXt-50-D, with paper citations
- [`docs/dataset-v2-report.md`](docs/dataset-v2-report.md): construction of the 15-label dataset v2

- [`docs/waste30-cleaning.md`](docs/waste30-cleaning.md): cleaning method and findings
- [`docs/external-data.md`](docs/external-data.md): external sources, licences, leak checks, balancing
- [`docs/agy-data-audit.md`](docs/agy-data-audit.md): independent audit of the cleaned set
- [`docs/wastenet-v3-audit.md`](docs/wastenet-v3-audit.md): comparison with WasteNet v3
- [`docs/report/`](docs/report/): dataset card, charts and tables

## Licences and citation

- alistairking images: educational, research and non-commercial use. Cite: Alistair King, www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification.
- External images keep their own licences, recorded per image in `manifest.csv`:
  - CC0, CC BY, CC BY-SA;
  - CC BY 2.0 (Open Images);
  - CC BY-NC-SA 4.0 (RealWaste).
- Use WasteWise-30 for non-commercial research only.

**Topics:** `waste-classification` `recycling` `dataset-curation` `data-cleaning` `computer-vision` `image-classification` `deduplication` `label-noise` `clip` `kaggle`
