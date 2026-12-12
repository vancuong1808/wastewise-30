# Independent Data Audit: Waste-30 Cleaning Pipeline vs. WasteNet v3

**Date:** 2026-12-12  
**Inputs Audited:**
- `decisions/agy_review.csv` (Part A full visual review of all 847 uncertain kept candidates across `sheet_000.jpg`–`sheet_028.jpg`)
- `data/clean/manifest.csv` (15,000 raw rows, 8,716 kept before Part A)
- `data/clean/compare_wastenet.json`
- WasteNet v3 `split.csv` (11,448 rows: 10,379 `alistairking` + 1,069 external)
- `src/clean_waste30.py` (read-only code audit)

---

## 1. Part A Visual Review Totals & Implication for Residual Junk

All **847** uncertain kept images in `candidates.csv` were visually reviewed (`agy_review.csv`):

| Decision | Count | Share of 847 | Share of 8,716 Kept |
|---|---:|---:|---:|
| **Drop** | **496** | **58.6%** | **5.69%** |
| **Keep** | **334** | **39.4%** | 3.83% |
| **Relabel** | **17** | **2.0%** | 0.20% |
| **Total Reviewed** | **847** | 100.0% | 9.72% |

### 1.1 Breakdown by Trigger Flag (`why`) — Measured

| Trigger (`why`) | Total | Keep | Drop | Drop % | Relabel |
|---|---:|---:|---:|---:|---:|
| `offtopic_weak` | 382 | 168 | 212 | **55.5%** | 2 |
| `wastenet_dropped` (no CLIP flag!) | 221 | 105 | 101 | **45.7%** | **15** |
| `digital` | 123 | 44 | 79 | **64.2%** | 0 |
| `offtopic_weak\|wastenet_dropped` | 84 | 10 | 74 | **88.1%** | 0 |
| `offtopic_weak\|digital` | 23 | 6 | 17 | **73.9%** | 0 |
| `digital\|wastenet_dropped` | 10 | 1 | 9 | **90.0%** | 0 |
| `offtopic_weak\|digital\|wastenet_dropped` | 4 | 0 | 4 | **100.0%** | 0 |

**Key Finding:** Any intersection of two or more signals (`offtopic_weak|wastenet_dropped`, `digital|wastenet_dropped`, etc.) is **88–100% junk**. Conversely, `wastenet_dropped` alone (221 images that received **zero** CLIP flags) still contained **101 junk images (45.7%)** and **15 mislabeled images (6.8%)**—confirming that single-model CLIP filtering has concrete blind spots.

### 1.2 Breakdown by Drop Reason (496 Drops) — Measured

| Drop Reason Category | Count | Share of 496 Drops | Examples Observed on Sheets |
|---|---:|---:|---|
| Infographics / banners / templates / screenshots | 122 | 24.6% | Newspaper lorem-ipsum templates, market-share charts, "Paperless Office" banners |
| Office supplies / shredders / organizers | 64 | 12.9% | Paper shredders, ring binders, letter trays, paper/binder clips, paper cutters |
| DIY crafts / upcycled art / sculptures | 56 | 11.3% | Pinterest "20 Crafts with Plastic Soda Bottles" collages, soda-can wreaths/fish/flowers |
| Wrong object / wrong material | 54 | 10.9% | Bamboo straws (`plastic_straws`), plastic/red Solo cups (`paper_cups`), sealed tea boxes (`tea_bags`), whole eggs/dinosaur toys (`eggshells`), fabric totes (`plastic_shopping_bags`) |
| Aluminum foil trays / foil packs | 49 | 9.9% | Foil takeaway/baking trays filed under `aluminum_food_cans` |
| People modelling outfits / mannequins | 43 | 8.7% | Full-body fashion photos & historical costumes filed under `clothing` |
| Wrong metal / kitchenware | 41 | 8.3% | Steel hotel pans, canisters, bento lunchboxes, bowls, colanders, dog-food bins (`steel_food_cans`) |
| Clip art / flat vectors | 38 | 7.7% | VectorStock/ClipartOf icons on checkerboards or solid black |
| Scenes / interiors / monuments | 23 | 4.6% | 6 photos of the giant concrete Dixie Cup monument (`paper_cups`), messy offices, supermarket aisles, molten steel foundry (`steel_food_cans`) |
| Other (digital composites, industrial bulk bag, etc.) | 6 | 1.2% | Papers flying into laptops, FIBC bulk bag, 3D newspaper globe |

**Relabels (17 total):** 11 `aluminum_food_cans → aluminum_soda_cans` (crushed/piled soda cans), 2 `plastic_soda_bottles → glass_beverage_bottles`, 1 `paper_cups → styrofoam_cups`, 1 `plastic_food_containers → glass_food_jars`, 1 `plastic_trash_bags → plastic_shopping_bags`, 1 `styrofoam_cups → plastic_cup_lids`.

### 1.3 Breakdown by Class (Before vs. After Applying Part A) — Measured

| Class | Kept Before | Reviewed | Keep | Drop | Relabel Out | Kept After Part A |
|---|---:|---:|---:|---:|---:|---:|
| `office_paper` | 275 | 126 | 25 | **101** | 0 | **174** |
| `aluminum_food_cans` | 229 | 75 | 8 | **56** | **11** | **162** |
| `clothing` | 204 | 53 | 2 | **51** | 0 | **153** |
| `plastic_soda_bottles` | 262 | 47 | 2 | **43** | 2 | **217** |
| `steel_food_cans` | 214 | 69 | 27 | **42** | 0 | **172** |
| `newspaper` | 254 | 68 | 42 | **26** | 0 | **228** |
| `paper_cups` | 328 | 36 | 12 | **23** | 1 | **304** |
| `plastic_shopping_bags` | 297 | 22 | 7 | **15** | 0 | **283** |
| `tea_bags` | 329 | 21 | 8 | **13** | 0 | **316** |
| `cardboard_packaging` | 208 | 19 | 7 | **12** | 0 | **196** |
| `food_waste` | 257 | 17 | 5 | **12** | 0 | **245** |
| `aluminum_soda_cans` | 343 | 35 | 24 | **11** | 0 | **343** (+11 in) |
| `cardboard_boxes` | 224 | 24 | 14 | **10** | 0 | **214** |
| `eggshells` | 318 | 9 | 0 | **9** | 0 | **309** |
| `plastic_straws` | 314 | 10 | 1 | **9** | 0 | **305** |
| `glass_beverage_bottles` | 313 | 19 | 11 | **8** | 0 | **307** (+2 in) |
| `magazines` | 358 | 34 | 26 | **8** | 0 | **350** |
| `aerosol_cans` | 289 | 14 | 8 | **6** | 0 | **283** |
| `plastic_detergent_bottles` | 325 | 17 | 11 | **6** | 0 | **319** |
| `plastic_water_bottles` | 332 | 22 | 16 | **6** | 0 | **326** |
| `shoes` | 433 | 14 | 8 | **6** | 0 | **427** |
| `glass_food_jars` | 332 | 25 | 21 | **4** | 0 | **329** (+1 in) |
| `plastic_food_containers` | 278 | 24 | 19 | **4** | 1 | **273** |
| `plastic_trash_bags` | 266 | 7 | 2 | **4** | 1 | **261** |
| `styrofoam_cups` | 283 | 8 | 3 | **4** | 1 | **279** (+1 in) |
| `coffee_grounds` | 273 | 3 | 0 | **3** | 0 | **270** |
| `glass_cosmetic_containers` | 296 | 9 | 7 | **2** | 0 | **294** |
| `plastic_cup_lids` | 298 | 13 | 11 | **2** | 0 | **297** (+1 in) |
| `disposable_plastic_cutlery` | 322 | 2 | 2 | **0** | 0 | **322** |
| `styrofoam_food_containers` | 262 | 5 | 5 | **0** | 0 | **262** |
| **Total** | **8,716** | **847** | **334** | **496** | **17** | **8,220** |

### 1.4 Implication for Residual Junk Rate
- **Pre-Part-A cleaned set (8,716 images):** `waste30-cleaning.md` estimated ~160 residual junk images (~1.8%). Part A **measures at least 496 junk images (5.69%) + 17 mislabels (0.20%)**—more than **3× higher** than the prior estimate. In the worst classes (`office_paper`, `aluminum_food_cans`, `clothing`, `steel_food_cans`, `plastic_soda_bottles`), 16–37% of the pre-Part-A kept rows were junk or mislabeled.
- **Post-Part-A cleaned set (8,220 images):** The 7,869 unreviewed images have zero CLIP flags *and* were kept by WasteNet v3. **Estimate:** based on remaining blind spots (e.g., `PEOPLE_OK` bypassing soft-absent on `clothing`, and ~12 subtle near-duplicate pairs spotted visually across the 29 sheets), residual junk in the unreviewed core is estimated at **~1.0–2.0% (~80–160 images)**, mostly `clothing` models and unmerged cropped/watermarked near-duplicates.

---

## 2. Our Cleaned Set vs. WasteNet v3

| Dimension | Ours (Pre-Part-A) | **Ours + Part A (Recommended)** | WasteNet v3 (All) | WasteNet v3 (`alistairking` only) | Measurement Basis |
|---|---:|---:|---:|---:|---|
| **Total images** | 8,716 | **8,220** | 11,448 | 10,379 | Measured |
| **Redundant dup copies inside** | 0 (by `group_id`) | **0** (by `group_id`) | ≥1,425 | 1,425 (13.7%) | Measured via our `group_id` |
| **Cross-split dup group leakage** | 0 (group split) | **0** (group split) | **13 groups** (7 tr/val, 4 tr/te, 2 tr/val/te) | 13 groups | Measured via our `group_id` |
| **Confirmed/high-conf junk** | ≥496 (5.7%) + est. ~1–2% | **est. ~1–2% (~80–160)** | **≥900+ (~8.7% on AK)** + unverified ext. | 634 auto (~95% junk) + **302 Part-A drops** | Measured + est. |
| **Test-set junk rate** | ~5.7% (if unreviewed) | **est. ~1–2%** | **~9.1%** (96 auto + 46 Part-A in 1,557) | ~9.1% + 186 dup copies (11.9%) | Measured on WN test |
| **Label fixes applied** | 62 | **79** (62 + 17 Part A) | 0 (16+ known wrong labels left) | 0 | Measured |
| **Per-class min / median / max** | 204 / 292.5 / 433 (2.12×) | 153 / 283.0 / 427 (**2.79×**) | 198 / 383.0 / 525 (**2.65×**) | — | Measured |
| **Scene mix (`studio` / `scene`)** | 7,340 / 1,376 (84.2% studio) | ~84% studio | 8,728 / 1,651 (AK) + 1,069 ext. | 8,728 / 1,651 (84.1% studio) | Measured |
| **External real-world images** | 0 | 0 | **1,069** (all in `train`: 476 field, 593 web) | 0 | Measured |

### Verdict: Is Our Cleaned Set Better or Worse than WasteNet v3?
- **As Evaluation (Val/Test) Data: Ours + Part A is decisively better.** WasteNet v3's test set (`n=1,557`, all from `alistairking`) contains **~9.1% junk** (96 non-duplicate images our CLIP checks dropped + 46 images visually confirmed junk in Part A), **186 redundant duplicate copies (11.9%)**, and **6 duplicate groups that leak from `train` into `test`**. Evaluating ResNet architectures on WasteNet v3's test set adds a ~9% label-noise floor and inflates scores via duplicate weighting.
- **As Training Data: Ours + Part A is much cleaner, with one caveat (the 1,069 external images).**
  - On the shared `alistairking` base, WasteNet v3 keeps **1,425 redundant duplicate copies**, **~900+ junk images**, and **0 label fixes**. Our `Ours + Part A` set removes 496 visually verified junk images and applies 79 label fixes, giving a much cleaner gradient signal for ResNet-18/34/50 trained from scratch.
  - **What WasteNet v3 adds (1,069 external images):** All 1,069 external images (`trashbox` 357, `taco` 318, `realwaste` 127, `garbage12` 89, `phenomsg` 82, `commons` 65, `warp` 31; 476 `external_field` + 593 `external_web`) are placed strictly in `train` across all 30 classes (top: `food_waste` 112, `paper_cups` 97, `aerosol_cans` 83, `cardboard_packaging` 77). Because the cleaned `alistairking` set is **84.2% studio**, these 476 `external_field` images are genuinely valuable for real-world generalization—**provided** they are audited through the same cleaning/dedup pipeline (their junk rate and near-duplicate overlap with `alistairking` test are currently **unverified**).
  - **Class balance trade-off:** Applying Part A drops `clothing` to 153, `aluminum_food_cans` to 162, `steel_food_cans` to 172, and `office_paper` to 174 (max/min ratio 2.79× vs. 2.65× in WasteNet v3). This is mild imbalance—easily handled by macro-F1 reporting and mild class-balanced sampling or loss weighting if needed, and far preferable to padding those classes with 42–101 junk images.

---

## 3. What Our Cleaning Pipeline (`src/clean_waste30.py`) Still Misses & Concrete Fixes

1. **`PEOPLE_OK = {"clothing", "shoes"}` (line 556) lets fashion models flood `clothing`:**
   - Exempting `clothing` from `ABSENT_SOFT` allowed **43+ fashion-model / runway / full-body portraits** to survive into `candidates.csv` (51 of 53 `clothing` candidates were dropped in Part A).
   - **Fix:** Remove `"clothing"` from `PEOPLE_OK`. Add `"a fashion model posing in an outfit."` and `"a full-body portrait of a person modelling clothes."` to `DISTRACTORS` (keep `"shoes"` only if close-up feet/shoes are acceptable).

2. **Missing Distractor Prompts & Flag-Only `DISTRACTORS_EXT` (lines 480–506):**
   - Part A revealed major junk clusters that CLIP never flagged (`wastenet_dropped`-only): **34 DIY craft collages** in `plastic_soda_bottles`, **6 photos of the giant Dixie Cup monument** in `paper_cups`, **4 bamboo straw** images in `plastic_straws`, **10 soda cans** in `aluminum_food_cans`, and **13 tea-box/meme** images in `tea_bags`. Meanwhile `DISTRACTORS_EXT` caught foil trays, steel pans, and office accessories with 55.5%–88.1% drop precision, yet only flagged them.
   - **Fix:** Add `"a DIY craft collage or upcycling tutorial."`, `"bamboo wooden drinking straws."`, `"a closed retail cardboard tea box."`, and `"a giant roadside statue or novelty building."` to `DISTRACTORS`. Use class-conditional negative prompts (e.g., `foil tray` for `aluminum_food_cans`; `paper shredder / desk organizer / ring binders` for `office_paper`; `stainless steel pan / lunchbox / canister` for `steel_food_cans`) so they auto-drop cleanly without harming unrelated classes.

3. **Near-Duplicate Dedup (`NEAR_DUP_CORR = 0.97`, line 40) Misses Cropped / Watermarked Copies:**
   - Visual review caught **≥12 near-duplicate pairs** that survived into the kept set (`31/50`, `536/700`, `630/1361`, `656/684`, `1704/1981`, `8166/8211`, `9660/9946`, `10260/10482`, `10664/10707`, `11521/11750`, `13142/13469`, `13318/13334`) because a watermark strip, slight crop, or aspect-ratio shift pushes pixel-aligned 64×64 correlation below `0.97` despite identical source photos.
   - **Fix:** Add a second union-find pass merging pairs with **CLIP cosine ≥ 0.965** (or DINOv2 cosine ≥ 0.95) even when pixel correlation is `0.85–0.97`, or compute `phash` + center-cropped correlation to catch border/watermark strips.

4. **Dedup Representative Choice (lines 693–698) Biases Heavily Toward `default` / Studio:**
   - Keeping the group member with highest `oof[id, final_label]` and tie-breaking by `int(id)` (where `default` always precedes `real_world` alphabetically) caused **2,166 of 2,550 (84.9%)** mixed-domain duplicate groups to keep the `default` copy and only **384 (15.1%)** to keep `real_world`. It also systematically selects the easiest, most CLIP-prototypical image in each group.
   - **Fix:** Break ties (and select representatives among identical-label group members) by **image quality (`sharpness`, `file_bytes`, absence of watermark borders)** rather than `oof` confidence + `id`.

5. **`scene` Metadata (`white_border >= 0.6`, line 705) Is Too Coarse:**
   - Only pure-white border pixels (`R,G,B > 235`) count as `studio`. In `manifest.csv`, 7,340 (84.2%) kept images are `studio` and 1,376 (15.8%) are `scene`—yet 339 `scene` images have `white_border` in `[0.50, 0.59]`, and dark/gray/colored-backdrop studio product renders (e.g., IDs `2009`, `9109`, `10694`, `13317`) are misclassified as `scene`.
   - **Fix:** Define `studio` by **low border color standard deviation** (`border.std(axis=0).mean() < 15`) or uniform-color corner flood-fill fraction (catching white, black, gray, and colored studio backdrops), and validate accuracy on a 100-image stratified check.

6. **Ambiguous-Pair Policy (`AMBIGUOUS_PAIRS`, lines 551–554 & 676–679):**
   - Dropping all 188 cross-labeled groups (712 rows) eliminates contradictory ground truth, which is right, but it leaves `aluminum_food_cans` (162) and `steel_food_cans` (172) as two of the smallest classes while 109 unconflicting `ambiguous_pair`-flagged images remain.
   - **Fix:** Keep the 30-class label space for comparability, **and always report a secondary 28-class merged-pair metric** (merging `aluminum_food_cans + steel_food_cans` and `cardboard_boxes + cardboard_packaging`) alongside 30-class Accuracy and Macro-F1.

---

## 4. Recommendation: Training Data, Split Strategy & Ablations

### 4.1 Recommended Dataset for ResNet-18 / 34 / 50 Baselines
1. **Primary Clean Benchmark (`Waste30-Clean-v2`, `n = 8,220`):** Start from `manifest.csv` kept rows (8,716), apply all **847 Part A decisions** (`agy_review.csv`: −496 drops, 17 relabels), and run one quick second-pass near-dup grouping (`CLIP cos ≥ 0.965`) to catch the ~12+ cropped/watermarked pairs before splitting.
2. **Do NOT use WasteNet v3's `val` or `test` splits** (~9.1% junk, 11.9% duplicate copies, 6 train→test leaked groups).
3. **Optional Training Augmentation (`Waste30-Clean-v2 + Audited External`, train-only):** If you want stronger real-world generalization beyond 84% studio photos, run the 1,069 WasteNet external images through `src/clean_waste30.py` (deduped against `Waste30-Clean-v2` val/test!) and add the surviving clean external images **strictly to `train`**, never to `val`/`test`.

### 4.2 Splitting Strategy
- Use **`StratifiedGroupKFold` / grouped stratified split** by **`group_id`**, stratified jointly on **`(final_label, scene)`** (after fixing the `scene` detector).
- Ratio: **70% train (~5,754) / 15% val (~1,233) / 15% test (~1,233)**. Freeze the split manifest once and share it across all ResNet-18/34/50 runs and all seeds (3 seeds for screening, 5 seeds for final comparison).
- Report four test metrics on every run: **30-class Accuracy**, **30-class Macro-F1**, **28-class merged-pair Accuracy/Macro-F1**, and **`scene`-only (non-studio) Macro-F1**.

### 4.3 Ablations to Prove the Data Choice
Run **ResNet-50** (same recipe, 3 seeds, **evaluated on the SAME frozen `Waste30-Clean-v2` test set** + optionally a separate external real-world field test set) across 4 training sets:

| Training Set | What It Proves |
|---|---|
| **D1: Raw `alistairking` (deduped only, ~8.7k)** vs. **D2: Ours pre-Part-A (8,716)** | Quantifies the gain of automatic CLIP cleaning (removing ~900 off-topic/absent/illustration images + 62 relabels). |
| **D2: Ours pre-Part-A (8,716)** vs. **D3: Ours + Part A (`Waste30-Clean-v2`, 8,220)** | Quantifies whether removing the 496 visually verified junk images & 17 relabels improves macro-F1—especially on `office_paper`, `clothing`, `aluminum_food_cans`, `steel_food_cans`, and `plastic_soda_bottles`. |
| **D3 (`Waste30-Clean-v2`)** vs. **D4 (`Waste30-Clean-v2` + audited 1,069 external in train)** | Tests whether adding real-world external training photos improves `scene`-slice and cross-domain Macro-F1 without hurting in-distribution 30-class accuracy. |
| **D3** vs. **D5 (WasteNet v3 `train`, evaluated on our clean test set, excluding any train/test overlap)** | Directly proves whether our cleaner training set beats WasteNet v3's larger-but-noisier training set on an uncontaminated test benchmark. |
