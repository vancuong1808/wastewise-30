# Waste-30 Clean

A cleaned and extended version of **Recyclable and Household Waste Classification** (alistairking, 15,000 images, 30 classes), built for honest benchmarking: no duplicate or cross-class copies, relabelled mistakes, and a clear split policy.

## Contents

- **10,448 images**, 30 classes, PNG/JPG; `manifest.csv` has one row per image.
- **Core (7,966)**: alistairking `default` + `real_world` images that survived cleaning. Only these may go to validation/test.
- **Train-only extras (2,482)**: `external` reviewed photos from other licensed sources, plus alistairking images restored after review: `stylized` (clear drawings/renders/digital pages), `worn` (garment crops, faces removed), `restored` (clothing racks/piles).

| domain | images | split policy |
|---|---:|---|
| default | 4,075 | train/val/test |
| real_world | 3,891 | train/val/test |
| external | 2,116 | train only |
| stylized | 153 | train only |
| worn | 181 | train only |
| restored | 32 | train only |

## manifest.csv

| column | meaning |
|---|---|
| path | file path relative to this dataset's root |
| label | class (after relabelling) |
| domain | default, real_world, external, stylized, worn, restored |
| group_id | near-duplicate group; keep a group in one split |
| split_policy | `any` (core) or `train_only` |
| source, license_note | origin and licence of each image |

## How it was built

1. `clean_waste30.py`: CLIP ViT-L/14 features, exact/near/flip duplicate groups, confident learning for label errors, zero-shot checks for absent/off-topic/graphic images, then visual review.
2. External collection and review (`collect_external.py`, `ingest_external.py`, `review_external.py`, `balance_external.py`): licence-checked sources, leak-checked against all raw images, every image reviewed.
3. Restore pass: dropped images with a clear object and a correct label came back as train-only; `crop_worn.py` crops garments out of people photos.
4. `build_train_manifest.py` packages everything; `report_dataset.py` writes this card and the charts in `report/`.

Splitting is done by the training notebook: core images are split 70/15/15 by class x domain using groups; train-only extras join train unless they are linked to a val/test image.

## Cleaning outcome of the raw 15,000

| outcome | images | restored as train-only |
|---|---:|---:|
| kept (relabelled where needed) | 7,966 | 0 |
| duplicate copy | 4,668 | 0 |
| same image filed under two classes | 748 | 0 |
| off-topic | 552 | 213 |
| target object absent | 293 | 0 |
| drawing / graphic / template | 366 | 110 |
| wrong object, people modelling, other | 407 | 42 |

## Licences and citation

- alistairking images: educational, research and non-commercial use. Cite: Alistair King, www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification
- External images keep their own licences (`license_note`), including CC BY / CC BY-SA, CC0, CC BY 2.0 (Open Images) and CC BY-NC-SA 4.0 (RealWaste). Use for non-commercial research only.

Charts and tables: `report/`.
