# External training-image audit

Current result (latest merge): **10,082 accepted images total = 7,966 alistairking + 2,116 external**. Active manifest: `data/external/external_manifest_v2.csv`. 20/30 classes remain below350. See Balancing round for current counts and the Claude corrections; the original audit below is historical.


All accepted additions have `split_policy=train_only`. Do not include them in validation or test.

Input: 1069 provenance-tracked WasteNet v3 external images. Accepted: **916**. Dropped: **153**. Visual decisions recorded for **255** flagged images.

Decoded 1069 inputs; 124 were excluded before embedding because their short side was below 96 pixels. Embedded 945 processed images. Review decisions: 29 drop, 215 keep, 11 relabel. Quality metadata for size-excluded inputs describes the original image; their processed path and model scores are empty, and `input_path` identifies the original source file.

## Per source

| Source | Input | Accepted | Dropped | Drop reasons |
|---|---:|---:|---:|---|
| commons | 65 | 63 | 2 | wrong_object: reusable bowls and tableware: 1; processed_biofuel: manufactured coffee fuel logs: 1 |
| garbage12 | 89 | 89 | 0 |  |
| phenomsg | 82 | 81 | 1 | illustration: branded clamshell product render: 1 |
| realwaste | 127 | 127 | 0 |  |
| taco | 318 | 192 | 126 | tiny: 118; wrong_material: wooden utensil: 2; target_unrecognizable: narrow cropped strip without utensil head: 1; wrong_object: paper shopping bag outside the 30 classes: 1; wrong_object: loose retail advertisement without a magazine: 1; target_obscured: gravel obscures the presumed cup: 1; target_unrecognizable: lid cropped to an indistinct edge: 1; target_unrecognizable: close crop of white material without cup shape: 1 |
| trashbox | 357 | 339 | 18 | wrong_object: restaurant promotional flyer: 1; scanned_document: flat digital newspaper page: 1; wrong_object: refillable pump spray bottles rather than aerosol cans: 1; screenshot: newspaper displayed in a browser: 1; wrong_material: wooden spice organizer: 1; wrong_object: decorative lantern: 1; uncertain_use: generic bulk plastic barrel without food-container evidence: 1; illustration: explicit paper cup mockup: 1; uncertain_use: novelty apothecary bottle without cosmetic evidence: 1; wrong_object: refillable oil sprayer with spout: 1; upcycled_craft: cardboard room partitions: 1; upcycled_craft: child assembling cardboard costume: 1; scanned_document: historic newspaper scan: 1; collage: cardboard and plastic crate panels: 1; upcycled_craft: decorative sewn-button paper bag: 1; template: fake newspaper with placeholder headlines: 1; upcycled_craft: laser-cut cardboard castle parts: 1; wrong_object: open paint tins with stirring sticks: 1 |
| warp | 31 | 25 | 6 | tiny: 6 |

## Per class

Input/drop counts use original labels; additions use final reviewed labels.

| Class | Input | Dropped | Relabel out | Relabel in | Train-only additions | Drop reasons |
|---|---:|---:|---:|---:|---:|---|
| aerosol_cans | 83 | 4 | 0 | 0 | 79 | wrong_object: refillable pump spray bottles rather than aerosol cans: 1; wrong_object: decorative lantern: 1; wrong_object: refillable oil sprayer with spout: 1; wrong_object: open paint tins with stirring sticks: 1 |
| aluminum_food_cans | 1 | 0 | 0 | 0 | 1 |  |
| aluminum_soda_cans | 26 | 1 | 0 | 0 | 25 | tiny: 1 |
| cardboard_boxes | 45 | 1 | 0 | 0 | 44 | tiny: 1 |
| cardboard_packaging | 77 | 8 | 0 | 0 | 69 | tiny: 3; upcycled_craft: cardboard room partitions: 1; upcycled_craft: child assembling cardboard costume: 1; collage: cardboard and plastic crate panels: 1; upcycled_craft: decorative sewn-button paper bag: 1; upcycled_craft: laser-cut cardboard castle parts: 1 |
| clothing | 44 | 0 | 0 | 0 | 44 |  |
| coffee_grounds | 19 | 1 | 0 | 0 | 18 | processed_biofuel: manufactured coffee fuel logs: 1 |
| disposable_plastic_cutlery | 25 | 13 | 0 | 0 | 12 | wrong_material: wooden utensil: 2; tiny: 10; target_unrecognizable: narrow cropped strip without utensil head: 1 |
| eggshells | 26 | 0 | 0 | 5 | 31 |  |
| food_waste | 112 | 1 | 5 | 0 | 106 | tiny: 1 |
| glass_beverage_bottles | 31 | 11 | 0 | 1 | 21 | tiny: 11 |
| glass_cosmetic_containers | 7 | 1 | 0 | 0 | 6 | uncertain_use: novelty apothecary bottle without cosmetic evidence: 1 |
| glass_food_jars | 5 | 1 | 0 | 2 | 6 | tiny: 1 |
| magazines | 12 | 4 | 0 | 1 | 9 | wrong_object: loose retail advertisement without a magazine: 1; tiny: 2; wrong_object: restaurant promotional flyer: 1 |
| newspaper | 35 | 4 | 1 | 0 | 30 | scanned_document: flat digital newspaper page: 1; screenshot: newspaper displayed in a browser: 1; scanned_document: historic newspaper scan: 1; template: fake newspaper with placeholder headlines: 1 |
| office_paper | 16 | 0 | 0 | 0 | 16 |  |
| paper_cups | 97 | 16 | 0 | 1 | 82 | tiny: 12; wrong_object: paper shopping bag outside the 30 classes: 1; target_obscured: gravel obscures the presumed cup: 1; target_unrecognizable: close crop of white material without cup shape: 1; illustration: explicit paper cup mockup: 1 |
| plastic_cup_lids | 18 | 6 | 0 | 0 | 12 | tiny: 5; target_unrecognizable: lid cropped to an indistinct edge: 1 |
| plastic_detergent_bottles | 25 | 4 | 0 | 0 | 21 | tiny: 4 |
| plastic_food_containers | 62 | 12 | 2 | 1 | 49 | tiny: 10; wrong_material: wooden spice organizer: 1; uncertain_use: generic bulk plastic barrel without food-container evidence: 1 |
| plastic_shopping_bags | 34 | 8 | 0 | 0 | 26 | tiny: 8 |
| plastic_soda_bottles | 8 | 2 | 0 | 0 | 6 | tiny: 2 |
| plastic_straws | 45 | 26 | 0 | 0 | 19 | tiny: 26 |
| plastic_trash_bags | 28 | 7 | 0 | 0 | 21 | tiny: 7 |
| plastic_water_bottles | 58 | 10 | 1 | 0 | 47 | tiny: 10 |
| shoes | 51 | 4 | 0 | 0 | 47 | tiny: 4 |
| steel_food_cans | 3 | 0 | 0 | 0 | 3 |  |
| styrofoam_cups | 24 | 0 | 1 | 0 | 23 |  |
| styrofoam_food_containers | 42 | 8 | 1 | 0 | 33 | wrong_object: reusable bowls and tableware: 1; illustration: branded clamshell product render: 1; tiny: 6 |
| tea_bags | 10 | 0 | 0 | 0 | 10 |  |

## Leakage and duplicate checks

Compared against all 15,000 raw alistairking images, including raw images excluded by cleaning. Confirmed 0 external/raw pairs involving 0 external images. 0 rows excluded by the leak guard (including connected external duplicate group members).

Confirmed 0 duplicate pairs within the eligible external set; 0 duplicate representatives excluded.

Candidate cosine ≥0.93; verification is 64x64 gray normalized correlation ≥0.97, including horizontal flips. Both original field of view and delivered center crop are checked against raw images. External groups use exact pixel hashes plus the same cosine/correlation rule. IDs are namespaced `external_*`. `alistairking_matches.csv` records every confirmed pair; nearest fields record the highest-cosine raw neighbor, with separate matched fields for confirmed duplicates.

## Brightness and scene shortcut

| Set | Images | Mean gray brightness (0-255) | Median | White-border studio proxy |
|---|---:|---:|---:|---:|
| Accepted external | 916 | 150.0 | 150.7 | 162 (17.7%) |
| Cleaned alistairking snapshot | 8219 | 186.9 | 191.7 | 6900 (84.0%) |

Brightness is measured on the delivered 256x256 crop using the cleaner's grayscale mean. The studio proxy uses the same white-border ≥0.6 rule for both sets; it misses colored studio backdrops and is not a semantic scene annotation. External sources and classes have different scene/brightness distributions, so source/background can remain a shortcut. Evaluate macro-F1 and the scene slice on one frozen, group-disjoint alistairking test set; compare training with and without these additions.

## Reproduction and provenance

`src/ingest_external.py` imports the cleaner's loader, metadata, flag rules, contact sheets and off-topic scoring; it does not modify the cleaner or its outputs. CLIP ViT-L/14 original and flipped embeddings are fp16, with separate GPU forwards of at most 16 images. Logistic regression (C=2, max_iter=2000) is fit on the saved cleaned-manifest snapshot using final labels. These external probabilities are inference scores, not out-of-fold estimates. Target-absent and illustration formulas use the cached cleaner text embeddings. All flagged deliverable images are visually reviewed, including hard-rule and duplicate flags; leak-guard exclusions cannot be overridden by review.

Non-square inputs are resized preserving aspect ratio and center-cropped to 256x256; short side <96 is excluded. Provenance, source reference, author, licence note/URL, original SHA-256, scores and review reason are preserved per image. Dataset research-use notes are retained verbatim and do not imply redistribution permission. No optional new web images were collected.

Outputs: `data/external/external_manifest.csv`, `review.csv`, `candidates.csv`, `review_sheets/`, `summary.json`, `scoring_rules.json`, and `alistairking_manifest_snapshot.csv`. Rerun stages with `--stage scan,embed,dedup,score` then `--stage finalize` after review. CLIP-based checks share model blind spots; the correlation guard does not prove absence of every crop/watermark variant.

## Balancing round

### Claude correction of batches3 and5

The correction removes all48 listed accepted images and backfills12 valid surplus images: **2,152 -> 2,116 external**, **10,118 -> 10,082 total**. The relabelled ID3010 remains accepted as newspaper.

Applied `data/external/balance/claude_rereview_batch3_5.csv`: 48 drops and 1 relabel. ID3010 (batch3 local97) is newspaper (El Espectador). Exact CSV reasons and reviewer=claude are recorded in the batch audits and final manifests. All listed drops are excluded by ID and original SHA-256, including after surplus backfill. No scan/score rerun, collection or downloads were performed for this correction; finalize/verify and merge were rerun. Prior review CSVs and the pre-correction merged manifest are preserved under the external audit directory.

The v2 manifest is `data/external/external_manifest_v2.csv`. The original manifest remains the first-round audit. This round screened 3022 candidates and added **1200** reviewed images, bringing accepted external images to **2116**. Every accepted image is train-only.

Before/after below use the same final alistairking snapshot, read at merge time. The updated aim is 400 per class, minimum 350, and >10,000 distinct real photos overall. There are **10082** accepted images in total. No augmented copies are stored. Classes already at 400 receive no new images. External images are train-only; validation/test remain alistairking-only.

**Deliberate user-approved clothing exception:** clothing may exceed the 50% external cap to reach approximately 350 (about 75% external). With 85 base images, exactly 350 requires 265 external images, or 75.7%. The final table uses live counts and states the actual share. Every other class retains the 50% cap. Consequently, a class with fewer than 175 base images cannot reach the 350 minimum under the approved rules; this is reported rather than hidden or overridden.

| Class | Alistairking | External before | Total before | New | Total after | External share after | Shortfall |
|---|---:|---:|---:|---:|---:|---:|---:|
| aerosol_cans | 274 | 79 | 353 | 3 | 356 | 23.0% | 0 |
| aluminum_food_cans | 160 | 1 | 161 | 83 | 244 | 34.4% | 106 |
| aluminum_soda_cans | 338 | 25 | 363 | 35 | 398 | 15.1% | 0 |
| cardboard_boxes | 207 | 44 | 251 | 74 | 325 | 36.3% | 25 |
| cardboard_packaging | 192 | 69 | 261 | 64 | 325 | 40.9% | 25 |
| clothing | 85 | 44 | 129 | 221 | 350 | 75.7% | 0 |
| coffee_grounds | 267 | 18 | 285 | 10 | 295 | 9.5% | 55 |
| disposable_plastic_cutlery | 317 | 12 | 329 | 0 | 329 | 3.6% | 21 |
| eggshells | 304 | 31 | 335 | 0 | 335 | 9.3% | 15 |
| food_waste | 242 | 106 | 348 | 0 | 348 | 30.5% | 2 |
| glass_beverage_bottles | 306 | 21 | 327 | 4 | 331 | 7.6% | 19 |
| glass_cosmetic_containers | 289 | 6 | 295 | 23 | 318 | 9.1% | 32 |
| glass_food_jars | 318 | 6 | 324 | 2 | 326 | 2.5% | 24 |
| magazines | 346 | 9 | 355 | 15 | 370 | 6.5% | 0 |
| newspaper | 227 | 30 | 257 | 116 | 373 | 39.1% | 0 |
| office_paper | 172 | 16 | 188 | 147 | 335 | 48.7% | 15 |
| paper_cups | 290 | 82 | 372 | 6 | 378 | 23.3% | 0 |
| plastic_cup_lids | 291 | 12 | 303 | 34 | 337 | 13.6% | 13 |
| plastic_detergent_bottles | 309 | 21 | 330 | 37 | 367 | 15.8% | 0 |
| plastic_food_containers | 264 | 49 | 313 | 87 | 400 | 34.0% | 0 |
| plastic_shopping_bags | 271 | 26 | 297 | 21 | 318 | 14.8% | 32 |
| plastic_soda_bottles | 213 | 6 | 219 | 51 | 270 | 21.1% | 80 |
| plastic_straws | 295 | 19 | 314 | 1 | 315 | 6.3% | 35 |
| plastic_trash_bags | 255 | 21 | 276 | 33 | 309 | 17.5% | 41 |
| plastic_water_bottles | 322 | 47 | 369 | 6 | 375 | 14.1% | 0 |
| shoes | 425 | 47 | 472 | 0 | 472 | 10.0% | 0 |
| steel_food_cans | 167 | 3 | 170 | 74 | 244 | 31.6% | 106 |
| styrofoam_cups | 256 | 23 | 279 | 13 | 292 | 12.3% | 58 |
| styrofoam_food_containers | 252 | 33 | 285 | 39 | 324 | 22.2% | 26 |
| tea_bags | 312 | 10 | 322 | 1 | 323 | 3.4% | 27 |

### Remaining deficits and caps

- `aluminum_food_cans`: 244 total, 106 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. The external cap also limits its attainable total to 320. 2 otherwise eligible candidates were excluded by the brightness/scene guards.
- `cardboard_boxes`: 325 total, 25 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 4 otherwise eligible candidates were excluded by the brightness/scene guards.
- `cardboard_packaging`: 325 total, 25 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 8 otherwise eligible candidates were excluded by the brightness/scene guards.
- `coffee_grounds`: 295 total, 55 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 4 otherwise eligible candidates were excluded by the brightness/scene guards.
- `disposable_plastic_cutlery`: 329 total, 21 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `eggshells`: 335 total, 15 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `food_waste`: 348 total, 2 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `glass_beverage_bottles`: 331 total, 19 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 3 otherwise eligible candidates were excluded by the brightness/scene guards.
- `glass_cosmetic_containers`: 318 total, 32 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 7 otherwise eligible candidates were excluded by the brightness/scene guards.
- `glass_food_jars`: 326 total, 24 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `office_paper`: 335 total, 15 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. The external cap also limits its attainable total to 344. 2 otherwise eligible candidates were excluded by the brightness/scene guards.
- `plastic_cup_lids`: 337 total, 13 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `plastic_shopping_bags`: 318 total, 32 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `plastic_soda_bottles`: 270 total, 80 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 15 otherwise eligible candidates were excluded by the brightness/scene guards.
- `plastic_straws`: 315 total, 35 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `plastic_trash_bags`: 309 total, 41 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 19 otherwise eligible candidates were excluded by the brightness/scene guards.
- `steel_food_cans`: 244 total, 106 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. The external cap also limits its attainable total to 334. 17 otherwise eligible candidates were excluded by the brightness/scene guards.
- `styrofoam_cups`: 292 total, 58 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 3 otherwise eligible candidates were excluded by the brightness/scene guards.
- `styrofoam_food_containers`: 324 total, 26 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class.
- `tea_bags`: 323 total, 27 short. Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class. 1 otherwise eligible candidates were excluded by the brightness/scene guards.

Collection status: the total-image target and clothing350 target are reached; the minimum350 for every class remains unmet. Commons downloading returned HTTP429 with Retry-After600 seconds; the owned download job was stopped to honor that backoff, with all committed candidates audited. The metadata API still returned200. Evidence: `balance/commons_download_check.json`, `commons_connection_check.json`, `commons_backoff.json`. This is a collection blocker, not evidence that the categories or openly licensed sources are exhausted. No host or identity switching was used. The45 historical orphan downloads were recovered solely from exact cached Commons page IDs and complete licence/author metadata into `recovered_inputs`; no guessed provenance was admitted.

### Sources, licences and review

| Source | Candidates | New accepted | Flagged reviewed | Unflagged reviewed / unflagged | Licence |
|---|---:|---:|---:|---:|---|
| clothing_cc0 | 480 | 178 | 43 | 437 / 437 | CC0-1.0; author release and Kaggle dataset metadata verified |
| commons_balance | 869 | 211 | 589 | 280 / 280 | CC BY 2.0; CC BY 2.5; CC BY 3.0; CC BY 4.0; CC BY-SA 2.0; CC BY-SA 2.5; CC BY-SA 2.5 ca; CC BY-SA 3.0; CC BY-SA 4.0; CC0 |
| commons_recovered | 45 | 5 | 30 | 15 / 15 | CC BY 2.0; CC BY 2.5; CC BY 4.0; CC BY-SA 2.0; CC BY-SA 2.5; CC BY-SA 3.0; CC BY-SA 4.0; CC0 |
| openimages_balance | 173 | 49 | 148 | 25 / 25 | CC BY 2.0 image; CC BY 4.0 box annotation |
| openimages_labels | 631 | 138 | 511 | 120 / 120 | CC BY 2.0 image; CC BY 4.0 image-level annotation |
| realwaste_balance | 824 | 619 | 75 | 749 / 749 | CC BY-NC-SA 4.0 (authors); UCI separately lists CC BY 4.0; research use |

Commons: per-file CC0/CC BY/CC BY-SA license URLs and authors were read from the API; other licences were rejected. [Commons licensing](https://commons.wikimedia.org/wiki/Commons:Licensing).

Provenance scope: all newly accepted balancing rows require a source reference, author, licence note, licence URL and original SHA-256. The 916 original user-curated WasteNet rows are preserved with their supplied dataset research-use notes; 855 of those legacy accepted rows have no licence URL and 853 have no author in the supplied provenance. This round does not invent those missing fields or claim to have newly verified those legacy licences. The merged verification JSON records this distinction.

RealWaste: [UCI lists CC BY 4.0](https://archive.ics.uci.edu/dataset/908/realwaste), but [the authors specify CC BY-NC-SA 4.0](https://github.com/sam-single/realwaste). These additions retain the stricter noncommercial/share-alike research terms. Raw authorship and the downloaded archive hash are recorded.

Open Images: only image records listing CC BY 2.0 with an author were admitted; annotations are CC BY 4.0. The boxed source uses largest tin-can crops; the image-level source uses full photos with human-positive labels. Parent metadata and any box coordinates are retained per image. [Official image licences](https://storage.googleapis.com/openimages/web/factsfigures_v7.html), [metadata and downloads](https://storage.googleapis.com/openimages/web/download_v7.html). Source labels are provisional, not evidence of material composition.

Clothing: [Kaggle agrigorev/clothing-dataset-full](https://www.kaggle.com/datasets/agrigorev/clothing-dataset-full) authenticated dataset metadata specifies CC0-1.0, consistent with the [author's CC0 release](https://github.com/alexeygrigorev/clothing-dataset). Evidence is saved under `external/sources/clothing-dataset-full/` (dataset-metadata.json, images.csv, author_README.md). The author mirror supplies the same photo UUIDs at adequate resolution; one image per UUID is imported, with contributor sender_id and curator recorded per image. Full-size/resized variants are never counted twice. Batch4 was prepared only after batch3 finalized and merged, and excluded batches1-3 by source reference and SHA before the full image leak guard.

All deliverable new candidates were visually reviewed, including unflagged candidates (the separate random sample is marked in scored.csv). Garments flat, hung, on a mannequin or piled are allowed under the updated task; people modelling outfits, empty donation bins, diagrams, templates, foil trays and kitchen pans are excluded. The newer real-photo-only requirement excludes known renders. Hard duplicate exclusions cannot be overridden by review.

### Drops and duplicate guard

| Source | Drop reason | Rows |
|---|---|---:|
| clothing_cc0 | balance_target_or_external_cap | 295 |
| clothing_cc0 | duplicate_previous_external | 6 |
| clothing_cc0 | uncertain_garment_type_plain_rectangular_textile | 1 |
| commons_balance | bag_not_main_or_unrelated_scene | 8 |
| commons_balance | balance_target_or_external_cap | 33 |
| commons_balance | brightness_guard | 64 |
| commons_balance | ceramic_cup_fuel_log_equipment_or_not_real_target | 5 |
| commons_balance | duplicate_external | 2 |
| commons_balance | incomplete_provenance | 1 |
| commons_balance | person_shop_scene_or_not_a_garment | 44 |
| commons_balance | scene_person_mannequin_or_target_not_main | 53 |
| commons_balance | scene_wrong_object_or_bottle_not_main_subject | 49 |
| commons_balance | target_absent_or_scene | 2 |
| commons_balance | wrapper_tobacco_tin_or_target_absent | 4 |
| commons_balance | wrong_cup_material_foam_drink_not_foam_cup_or_target_not_main | 19 |
| commons_balance | wrong_drink_type_condiment_bottle_cap_or_unrecognizable_target | 3 |
| commons_balance | wrong_material_scene_or_target_not_main_subject | 10 |
| commons_balance | wrong_object | 1 |
| commons_balance | wrong_object_craft_or_paper_texture_only | 18 |
| commons_balance | wrong_object_craft_promotional_leaflet_or_target_absent | 33 |
| commons_balance | wrong_object_illustration_architecture_or_target_not_main | 50 |
| commons_balance | wrong_object_illustration_craft_or_bag_not_main | 38 |
| commons_balance | wrong_object_nonfood_container_or_detached_lid | 26 |
| commons_balance | wrong_object_or_target_absent | 65 |
| commons_balance | wrong_object_person_sculpture_or_empty_donation_bin | 67 |
| commons_balance | wrong_object_scene_craft_or_empty_bottle_crate | 14 |
| commons_balance | wrong_object_scene_texture_atlas_or_target_not_main | 48 |
| commons_balance | wrong_object_uncertain_use_render_or_target_not_main | 1 |
| commons_recovered | brightness_guard | 2 |
| commons_recovered | ceramic_cup_fuel_log_equipment_or_not_real_target | 36 |
| commons_recovered | duplicate_previous_external | 1 |
| commons_recovered | wrong_object | 1 |
| openimages_balance | balance_target_or_external_cap | 88 |
| openimages_balance | brightness_guard | 19 |
| openimages_balance | illustration_or_uncertain_nonmetal_container | 3 |
| openimages_balance | nonfood_can_plastic_tub_craft_or_fireworks | 5 |
| openimages_balance | nonfood_can_wrong_material_or_mixed_objects | 9 |
| openimages_labels | balance_target_or_external_cap | 4 |
| openimages_labels | brightness_guard | 21 |
| openimages_labels | ceramic_cup_not_styrofoam | 70 |
| openimages_labels | ceramic_cup_or_loose_tea_not_target | 59 |
| openimages_labels | ceramic_cup_or_straw_incidental_not_target | 69 |
| openimages_labels | drink_in_jar_not_food_jar | 2 |
| openimages_labels | flat_texture_or_engraving_without_real_photo_evidence | 2 |
| openimages_labels | not_office_paper_or_target_not_main | 53 |
| openimages_labels | not_office_paper_sheet | 13 |
| openimages_labels | packaging_not_shopping_bag_or_straw_incidental_in_drink | 61 |
| openimages_labels | target_absent_or_scene | 8 |
| openimages_labels | target_not_main_or_uncertain_material | 58 |
| openimages_labels | unclear_or_blurry | 3 |
| openimages_labels | wrong_object | 18 |
| openimages_labels | wrong_object_uncertain_use_render_or_target_not_main | 13 |
| openimages_labels | wrong_paper_type_or_not_shopping_bag | 39 |
| realwaste_balance | balance_target_or_external_cap | 33 |
| realwaste_balance | cap_wrapper_food_packaging_or_ambiguous_bag_type | 12 |
| realwaste_balance | detached_food_container_lid | 5 |
| realwaste_balance | detached_food_lid_or_unrecognizable_packaging | 5 |
| realwaste_balance | drinking_cup_without_lid_or_noncup_lid | 15 |
| realwaste_balance | duplicate_previous_external | 20 |
| realwaste_balance | foam_fragment_or_packaging_not_food_container | 4 |
| realwaste_balance | foil_tray_detached_lid_or_nonfood_object | 19 |
| realwaste_balance | marketing_brochure_or_folder_not_office_sheets | 3 |
| realwaste_balance | noncup_lid_cap_or_unrecognizable_plastic | 9 |
| realwaste_balance | packaging_foam_piece_not_a_cup | 3 |
| realwaste_balance | promotional_leaflet_not_newspaper | 8 |
| realwaste_balance | sieve_or_nonfood_paint_container | 3 |
| realwaste_balance | standalone_food_lid_or_wrapper_not_shopping_bag | 3 |
| realwaste_balance | unrecognizable_fabric_fragment_or_promotional_leaflet | 4 |
| realwaste_balance | wrapper_tobacco_tin_or_target_absent | 3 |
| realwaste_balance | wrong_drink_type_condiment_bottle_cap_or_unrecognizable_target | 33 |
| realwaste_balance | wrong_object_craft_promotional_leaflet_or_target_absent | 10 |
| realwaste_balance | wrong_object_nonfood_container_or_detached_lid | 13 |

Confirmed external/raw matching pairs: 0. Confirmed matches to earlier external images (including earlier balancing batches): 28. All 15,000 raw alistairking images and all earlier external images were checked, regardless of their keep/drop decision, with cosine >=0.93 and gray correlation >=0.97 including flips. Exact input SHA matches are excluded too. Within-batch duplicate groups retain a single representative; identifiers are namespaced across batches.

### Brightness and scene mix by class

External mean brightness: **150.0 -> 150.0**; uniform-backdrop studio proxy: **31.7% -> 37.1%**. Selection aims for a mixture of scene and studio candidates per class, with global guards preventing either external-domain gap from worsening. This uses the cleaner's updated rule for both rounds: border uniformity >=0.55 with >=2 matching corners, or white-border >=0.6. Unlike the earlier white-only proxy, this recognizes neutral gray/blue/black backgrounds. It is a composition proxy, not a semantic annotation: authentic RealWaste landfill-floor photos may also have uniform backgrounds. Source provenance still identifies these as field captures. Per-class all-data statistics use the same rule, including the current alistairking scene fields.

| Class | External brightness before | External brightness after | External studio before | External studio after | All-data brightness after | All-data studio after |
|---|---:|---:|---:|---:|---:|---:|
| aerosol_cans | 182.5 | 180.3 | 67.1% | 65.9% | 182.6 | 87.4% |
| aluminum_food_cans | 109.1 | 152.7 | 100.0% | 54.8% | 184.1 | 82.0% |
| aluminum_soda_cans | 125.0 | 132.9 | 48.0% | 28.3% | 176.6 | 81.4% |
| cardboard_boxes | 158.2 | 152.2 | 27.3% | 18.6% | 177.5 | 68.9% |
| cardboard_packaging | 153.3 | 156.1 | 13.0% | 19.5% | 180.8 | 64.6% |
| clothing | 123.7 | 143.4 | 22.7% | 50.2% | 148.8 | 60.0% |
| coffee_grounds | 138.7 | 137.5 | 33.3% | 50.0% | 158.0 | 90.5% |
| disposable_plastic_cutlery | 118.8 | 118.8 | 0.0% | 0.0% | 176.8 | 86.6% |
| eggshells | 146.1 | 146.1 | 25.8% | 25.8% | 176.1 | 87.8% |
| food_waste | 147.9 | 147.9 | 11.3% | 11.3% | 167.0 | 71.3% |
| glass_beverage_bottles | 124.1 | 131.7 | 19.0% | 24.0% | 200.4 | 81.6% |
| glass_cosmetic_containers | 204.9 | 173.8 | 66.7% | 55.2% | 190.2 | 83.3% |
| glass_food_jars | 140.9 | 141.3 | 50.0% | 37.5% | 203.7 | 90.2% |
| magazines | 130.3 | 146.4 | 22.2% | 25.0% | 165.7 | 94.9% |
| newspaper | 169.1 | 152.2 | 20.0% | 22.6% | 179.0 | 66.2% |
| office_paper | 200.7 | 157.9 | 62.5% | 57.7% | 176.2 | 78.2% |
| paper_cups | 171.1 | 168.9 | 58.5% | 58.0% | 182.5 | 83.3% |
| plastic_cup_lids | 145.9 | 147.3 | 16.7% | 30.4% | 180.0 | 79.5% |
| plastic_detergent_bottles | 119.0 | 139.5 | 19.0% | 25.9% | 194.5 | 83.1% |
| plastic_food_containers | 169.1 | 162.4 | 51.0% | 50.0% | 176.2 | 79.5% |
| plastic_shopping_bags | 132.3 | 138.2 | 15.4% | 27.7% | 173.7 | 81.4% |
| plastic_soda_bottles | 101.4 | 142.4 | 0.0% | 28.1% | 177.2 | 75.6% |
| plastic_straws | 128.3 | 127.3 | 0.0% | 0.0% | 179.3 | 87.6% |
| plastic_trash_bags | 84.4 | 108.3 | 4.8% | 3.7% | 161.9 | 78.6% |
| plastic_water_bottles | 140.1 | 142.8 | 29.8% | 26.4% | 185.5 | 86.1% |
| shoes | 152.7 | 152.7 | 48.9% | 48.9% | 176.4 | 88.1% |
| steel_food_cans | 143.1 | 151.9 | 66.7% | 48.1% | 177.3 | 83.2% |
| styrofoam_cups | 139.0 | 138.4 | 21.7% | 25.0% | 188.9 | 77.7% |
| styrofoam_food_containers | 148.1 | 152.0 | 24.2% | 41.7% | 189.4 | 80.9% |
| tea_bags | 140.1 | 137.3 | 20.0% | 18.2% | 185.4 | 86.1% |

All classes except the deliberate clothing exception keep the 50% cap. Shares cannot be equalized exactly while satisfying fixed class counts and caps. Use fixed group-disjoint alistairking validation/test data and report class and scene metrics. The specified correlation rule can miss materially cropped or watermarked copies; it is not proof of zero residual visual overlap.

Reproduction: `collect_external.py` (cached source collection), `balance_external.py --stage prepare` (immutable batches), `ingest_external.py --against-external ... --review-all` (CUDA features, scoring and review sheets), finalize/verify, then `balance_external.py --stage merge`. Audit evidence lives under `data/external/balance/`; per-image final decisions are in `balancing_decisions.csv`. No alistairking source or cleaner output was modified.
