# Waste-30 data cleaning (alistairking raw, 15,000 images)

Pipeline: `src/clean_waste30.py`. Comparison with WasteNet v3: `src/compare_wastenet.py`.
Outputs (manifest, review decisions, summary, evidence sheets): `data/clean/` (manifest, summary), `decisions/` (review decisions).
CLIP features and caches are recomputed into `data/clean`. GPU env: `E:/cnntention-data/clean-env`.

Splitting is not done here. The training pipeline splits the kept rows by `group_id`.

## How to run

```bash
export HF_HOME=E:/cnntention-data/hf-cache
E:/cnntention-data/clean-env/Scripts/python.exe src/clean_waste30.py \
  --raw data/raw/images/images --out data/clean --stage all
```

Stages: `scan → embed → dups → labels → content → sheets → finalize`. Each stage caches its output.
`review.csv` holds the human decisions, and those decisions override every automatic rule.

## What the raw data turned out to contain

| Finding | Count | Evidence |
|---|---|---|
| Unreadable, tiny or non-256 images | 0 | all 15,000 are PNG 256×256 |
| Exact pixel-duplicate pairs | 3,737 | 2,981 of them pair a `default` image with a `real_world` image |
| Near-duplicate pairs (CLIP cos ≥ 0.93, then 64×64 gray corr ≥ 0.97, flips included) | 9,954 | `chk_*` sheets: even corr 0.97 pairs are the same photo |
| Duplicate groups that carry different labels | 266 groups | `chk_exact_difflabel.jpg`: the same can is filed as aluminum and as steel food can |
| Unique images (duplicate groups) | 8,687 groups | |

Conclusions:
- The `default` / `real_world` folders do not separate domains. The same studio photo sits in both. The manifest keeps the source folder as `domain` and adds `scene` (`studio` / `scene`, measured from the border pixels).
- The source mixes `aluminum_food_cans` with `steel_food_cans`, and `cardboard_boxes` with `cardboard_packaging`: identical images are filed under both classes.

## Checks and thresholds

Each threshold was set by looking at contact sheets of each score band.

| Check | Method | Rule | Precision seen on sheets |
|---|---|---|---|
| Duplicates | exact pixel hash + CLIP candidates verified by pixel correlation | union-find `group_id`; keep 1 image per group (the one the label model is most confident about) | ~100% |
| Same image, different labels | group labels | ambiguous pair (alu/steel, boxes/packaging) → drop the group; otherwise the label with the highest mean out-of-fold probability (≥ 0.5) | - |
| Wrong label | CLIP ViT-L/14 features → 5-fold StratifiedGroupKFold logistic regression (OOF acc 92.7%) → confident learning (Northcutt 2021) | 47 non-ambiguous issues reviewed by eye: 38 relabel, 6 keep (model wrong), 3 drop | ~80% of suggestions correct |
| Wrong label inside an ambiguous pair | same | never relabel; flag `ambiguous_pair` | suggestions not trustworthy |
| Target absent | zero-shot: given class vs "empty / unrecognisable / messy scene" | p ≥ 0.30 drop; 0.10–0.30 and p_given < 0.5 drop (not for clothing/shoes) | ~95% |
| Off-topic | zero-shot: given class vs 15 distractors (infographic, map, TV, car, building, sculpture, people, shop, office…) | p ≥ 0.5 drop; 0.2–0.5 flag `offtopic_weak` | ≥ 0.9: ~100%, 0.5–0.9: ~80% |
| Off-topic, extended list (foil tray, steel pan, canisters, desk accessories, document, animals) | same | flag only | alone it removed ~40% valid images, so it is not used to drop |
| Illustration | zero-shot photo vs clip art / render / icon / catalog | p ≥ 0.9999 drop; 0.999–0.9999 flag `digital` | 0.9999+: ~100%; 0.999 band ~60% |

## Result

| | Raw | Cleaned (ours) |
|---|---|---|
| Images | 15,000 | **8,716** (8,654 keep + 62 relabel) |
| Per class | 500 | 204 – 433 (median 292) |
| Duplicates inside the data | 3,737 exact + ~10k near pairs | 0 (1 image per group) |

Drop reasons: duplicate 4,670 · same image in an ambiguous class pair 712 · off-topic 492 · target absent 289 · illustration 106 · unresolved conflict 12 · manual 3.

Flags on kept images (for ablations): `digital` 160 · `offtopic_weak` 493 · `ambiguous_pair` 109.

## Comparison with WasteNet v3 (alistairking part, same raw paths)

| | Ours | WasteNet v3 |
|---|---|---|
| Raw images kept | 8,716 | 10,379 |
| Redundant duplicate copies still inside | 0 | **1,425** (safe across splits thanks to group split, but they over-weight some images) |
| Kept images we judge junk (police cars, sports, anime, charts, logos, people modelling outfits…) | - | **635** non-duplicate images we drop; ~95% junk in a 36-image sample (`chk_only_wn.jpg`) |
| Kept images WasteNet removed (whole group) | **319**; ~50% junk in a sample (`chk_only_ours2.jpg`: foil trays filed as cans, steel pans, infographics, desk accessories) | - |
| Label fixes | 62 (38 by eye, 24 by group majority) | 0 |
| Same image under two labels | resolved (0 left) | 0 left |

Estimated junk left:
- ours: about 160 images (half of the 319);
- WasteNet v3: about 600 images, plus 1,425 duplicate copies.

Each method catches errors the other misses.

The strictest set is the 8,184 images that both keep, i.e. drop an image if either method drops it.

## Limitations

- Every automatic check uses one model (CLIP ViT-L/14). Its blind spots are shared across checks.
- A model trained on the cleaned set must be judged on a held-out test drawn from the same cleaned set. Using CLIP to clean the data does not leak into a ResNet trained from scratch.
- The about 160 residual junk images are concentrated in the can classes (foil trays, steel pans) and `office_paper` (desk accessories). Reviewing the `offtopic_weak` rows by eye would remove most of them.
- `aluminum_food_cans` vs `steel_food_cans` remains visually ambiguous by construction. Report it as a known confusion pair.

## Update: agy fixes

Applied fixes 1–5 from `docs/agy-data-audit.md` to `src/clean_waste30.py` (CPU-only rerun of `dups → labels → content → finalize` + `compare_wastenet.py`; `scan.csv` IDs and `embed` cache left untouched; prior v2 `manifest.csv` and `summary.json` backed up to `data/clean/backup_v2/`).

### Summary Before (`backup_v2`, post-review) vs. After (`v3`, agy fixes)

| Metric | Before (v2) | After (v3) | Delta / Notes |
|---|---:|---:|---|
| Unique duplicate groups (`dups.csv`) | 9,636 | **9,443** | −193 groups merged (+518 `near_pix`, +124 `near_crop` verified pairs) |
| Kept images (`keep` + `relabel`) | 8,219 (8,144 + 75) | **7,944** (7,878 + 66) | −275 kept (extra dups + clothing models + 5 newly surfaced `unreviewed` OOF label issues) |
| Kept per class (`min` / `median` / `max`) | 153 / 283 / 427 | **67** (`clothing`) / **272** / **425** | `clothing` drops 153 → 67 after removing fashion-model portraits |
| Kept source `domain` (`default` / `real_world`) | 5,070 / 3,149 (61.7% / 38.3%) | **4,061 / 3,883** (51.1% / 48.9%) | Nearly 50/50 after removing OOF + `id` bias |
| Mixed-domain dup rep picked (`default` / `real_world`) | 2,105 / 371 (85.0% / 15.0%) | **1,225 / 1,207** (50.4% / 49.6%) | Eliminates `default` representative bias |
| Kept `scene` (`studio` / `scene`) | 6,900 / 1,319 (84.0% / 16.0%) | **7,355 / 589** (92.6% / 7.4%) | Catches black/grey/coloured studio backdrops |
| WasteNet v3 comparison (`both_kept` / `only_ours` / `only_wn`) | 8,184 / 532 / 2,195 (pre-review) | **6,702 / 1,242 / 3,677** (agree 0.6721) | Higher `only_ours`/`only_wn` split reflects quality-based rep selection picking different copies of the same dup group |

### Per-Fix Verification & Measured Precision

1. **Near-dup second pass (`stage_dups`):**
   - Added Pass 2a (`CLIP cos ≥ 0.80` & `pixel_corr ≥ 0.985`, kind `near_pix`, **518** pairs) for watermarked/recompressed exact copies, and Pass 2b (`CLIP cos ≥ 0.965` & shifted `44×44` center-crop correlation `≥ 0.85`, kind `near_crop`, **124** pairs) for cropped/aspect-shifted copies.
   - **Visual precision:** **24/24 (100%)** on a random sample of newly merged `near_crop` pairs (`cos ≥ 0.965, shift_corr ≥ 0.85`), and **11/11 (100%)** on sampled `near_pix` pairs with `cos ≥ 0.80 & corr ≥ 0.985` (requiring `cos ≥ 0.80` prevented 4/16 false positives seen when running unconstrained `pixel_corr ≥ 0.97` on letterboxed dark images).
   - **12 audit pairs:** **5/12** merged directly (`31/50`, `630/1361`, `1704/1981`, `9660/9946`, `10260/10482`); of the remaining 7, 4 already had one or both members dropped by review/dedup, leaving only 3 pairs (`536/700`, `8166/8211`, `13142/13469`) whose heavy zoom/crop differences (`shift_corr` 0.27–0.73) cannot be merged safely without false positives.
2. **Quality-based representative choice (`rep_quality_key`):**
   - Replaced `(-oof_prob, int(id))` with `(has_border_strip, -eff_area, -sharpness, -file_bytes, sha256(pixel_sha256|path))`.
   - Mixed-domain group representative balance shifted from **85.0% `default` / 15.0% `real_world`** to **50.4% `default` / 49.6% `real_world`**.
3. **Uniform-backdrop scene detector (`compute_scene_stats`):**
   - Classified `studio` if `(border_unif ≥ 0.55 and corner_match ≥ 2) or white_border ≥ 0.60` (4px border pixels within `L_inf ≤ 18` of median border RGB; 8×8 corner medians within `L_inf ≤ 22`), cached in `scene_stats.csv` and exported as `border_unif`.
   - **Visual validation on 100-image stratified sample** (25 `wb ≥ 0.6`, 25 `0.1 ≤ wb < 0.6`, 50 `wb < 0.1`): accuracy improved from **44.0% → 80.0%** (+36.0 pp stratified; **66.0% → 73.6%** population-weighted; **34.0% → 86.0%** on the `wb < 0.1` dark/coloured-backdrop stratum).
4. **`clothing` soft-absent exemption & fashion-model distractors:**
   - Removed `"clothing"` from `PEOPLE_OK` (now `{"shoes"}`).
   - Encoded `"a fashion model wearing an outfit."` and `"a full-body portrait of a person modelling clothes."` into `distractor_clothing_text.npy` (when GPU had 3.47 GB free) and applied `p_offtopic_clothing ≥ 0.90` specifically to `clothing`.
   - **Visual check on all 107 candidate `clothing` drops:** the `0.50–0.89` band had **65% false positives** (13/20 were valid garments on racks/hangers/folded) and caused 9 false drops on `magazines`/`newspaper`/`shoes`, whereas **`≥ 0.90` achieved ~90% precision (~78/87)** with zero non-clothing collateral damage. Authoritative `review.csv` keeps (`#2667`, `#2830`) are preserved. Remaining clean `clothing` count: **67** (down from 153).
5. **28-class secondary metric column (`final_label_28`):**
   - Added `final_label_28` to `manifest.csv` merging `aluminum_food_cans + steel_food_cans → metal_food_cans` (327 kept) and `cardboard_boxes + cardboard_packaging → cardboard` (399 kept).
6. **Note on 5 `unreviewed` rows:** Re-fitting 5-fold OOF logistic regression on the updated `group_id` surfaced 5 new non-ambiguous `label_issue` rows (`#531`, `#1162`, `#5140`, `#5326`, `#10822`), marked `decision=unreviewed` per pipeline design.

## Update 2026-12-12: visual review by agy (pane t34)

Task: `docs/agy-data-task.md`. Report: `docs/agy-data-audit.md`. Decisions: `waste30-clean/agy_review.csv`, merged into `review.csv` with `reviewer=agy`.

agy reviewed all 847 uncertain kept images (flags `offtopic_weak`, `digital`, or the whole group dropped by WasteNet): drop 496, keep 334, relabel 17.

Claude spot-checked 42 random drops (~95% correct) and 30 keeps plus 12 relabels (correct). The earlier estimate of ~160 residual junk images was too low.

`finalize` now copies a reviewed decision to every unreviewed member of the same duplicate group, so a dropped representative is not replaced by its own copy.

Result: **8,219 kept** (8,144 keep + 75 relabel). Per class: 153–427, median 283. 6,900 studio / 1,319 scene.

Compared with WasteNet v3 on the same raw paths: 7,882 images are kept by both, 337 only by us, and 2,497 only by WasteNet.

Open follow-ups raised by agy (not applied yet):
1. near-dup second pass (CLIP cos ≥ 0.965) for cropped or watermarked copies; agy saw ≥12 pairs;
2. pick the duplicate representative by image quality instead of OOF confidence then id (now 85% of mixed groups keep the `default` copy);
3. better `scene` detector (uniform-backdrop test instead of white-only);
4. `clothing` should not be exempt from the soft-absent rule;
5. report a 28-class metric with the two ambiguous pairs merged;
6. clean the 1,069 WasteNet external images with the same pipeline before adding them to train.
