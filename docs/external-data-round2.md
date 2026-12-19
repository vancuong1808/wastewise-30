# External data round 2 — separate train-only candidates

Accepted **315** new photographs after per-image provenance, duplicate checks and visual review. The active manifests, training package and frozen validation/test split were not modified. These additions are **not integrated or trained**.

| Source | Downloaded candidates | Accepted | Rejected | Main exclusions |
|---|---:|---:|---:|---|
| clothing_cc0_round2 | 280 | 276 | 4 | near_existing_corr: 2; Noticeably blurred garment photograph; prefer sharper examples: 2 |
| commons_round2 | 271 | 39 | 232 | Cup/display/package/illustration or other object dominates; actual tea bag not clearly the main subject: 36; Scan/illustration/render, craft, exhibition sign, food or ambiguous paper type; not a clear real office-paper photograph: 31; Wrong object/material, studio/museum shot, prominent person, mixed contents or uncertain box/packaging identity: 30; Food, mixed objects, or unrelated scene dominates; packaging class not certain: 26 |

Metadata/collection exclusions are separate from downloaded-image counts: category_not_found: 13; previously_collected_source: 48; not_raster_photo: 23; missing_per_file_license_author_or_photo: 29; no_soda_identity_evidence: 11; aluminum_material_unverified: 67; title_indicates_scan_or_illustration: 2; author_unknown: 2; title_context_not_main_teabag: 25.

| Class | Existing active package (all splits) | New train-only | Combined inventory (not merged) | Gap to 100 new |
|---|---:|---:|---:|---:|
| cardboard_packaging | 335 | 12 | 347 | 88 |
| plastic_soda_bottles | 275 | 1 | 276 | 99 |
| steel_food_cans | 246 | 0 | 246 | 100 |
| aluminum_food_cans | 248 | 0 | 248 | 100 |
| office_paper | 346 | 4 | 350 | 96 |
| cardboard_boxes | 332 | 20 | 352 | 80 |
| tea_bags | 324 | 2 | 326 | 98 |
| clothing | 565 | 276 | 841 | 0 |

**Collection limit:** Wikimedia returned HTTP 429 twice (Retry-After 600s, 60s). The second pass began only after the first 600-second backoff. Collection stopped after the second refusal; the planned additional steel-can and flattened-cardboard categories were not completed. This is a rate/capacity limit, not evidence that all open sources are exhausted.

## Evidence and method

- Commons: [per-file licensing](https://commons.wikimedia.org/wiki/Commons:Licensing); each accepted file has an author, licence URI and landing page. Cached file-description HTML is keyed by the SHA-256 of its source URL. Generic category labels were provisional and could be rejected or relabelled visually.
- Clothing: [official CC0 LICENSE](https://github.com/alexeygrigorev/clothing-dataset/blob/master/LICENSE), [author release](https://github.com/alexeygrigorev/clothing-dataset), and released `images.csv`. Contributor `sender_id` is the available pseudonymous author identifier, recorded alongside the curator; individual legal names are not supplied or invented. Old UUIDs were excluded before download.
- Duplicate guard: **27,568 existing files**, including all **15,000 raw core** files, all **10,448 active packaged** files (thus validation/test), and previous external candidates. **5 downloaded candidates** were excluded by exact/near matching or connected duplicate groups. Full field of view and delivered center crop are compared with grayscale 64×64 centered normalized correlation ≥0.97, including horizontal flips, plus SHA-256. This removes the old CLIP ≥0.93 candidate gate: it is a conservative superset of that correlation check and may reject extra similar images. No model was trained or fitted. This guard still cannot prove absence of every heavily cropped/warped copy.
- Every downloaded candidate was visually reviewed using the delivered center crop, including the unflagged images; small or uncertain examples were rejected. Decisions identify the actual image by ID and input path. All accepted photographs therefore exceed the requested 10% / 20-image review minimum. No clear faces, scans, renders, heavy watermarks, uncertain materials, or mixed target classes were knowingly admitted.
- Preparation matches the existing aspect-preserving RGB 256×256 centered crop. Original input SHA-256 and delivered PNG SHA-256 are both recorded. New IDs and group IDs use a separate `e2_` namespace; every accepted row has `split_policy=train_only`.
- Requests use only `waste30-research/1.0`, no credentials or local personal information. Robots were checked. The Commons API endpoint was excluded by robots, so collection used permitted category/file pages. Broad low-yield categories were stopped after visual sampling (`blocked_categories.json`). HTTP 429/503 stops collection; `network_stop.json` records the 600-second Retry-After and cross-process backoff. Requests after the first backoff use a single stream at ≥3-second spacing, without host/identity switching.

## Sources not admitted

- [TACO official annotations](https://github.com/pedropro/TACO): the fetched annotation file has an empty `licenses` list and image-level `license: null`, with no individual author attribution. Its annotation/dataset release is not used to invent image rights. No images admitted.
- RealWaste: the [author repository](https://github.com/sam-single/realwaste) specifies CC BY-NC-SA while UCI lists CC BY. The conflicting noncommercial terms were not treated as the clearly open per-image permission required for this round. No images admitted.
- Open Images: [official release](https://storage.googleapis.com/openimages/web/download_v7.html) provides per-image CC BY metadata, but broad Tin can/Bottle/Paper labels do not establish the narrow material/use classes. Round 1 already used validation/test subsets; this pass did not download a new pool. It is not being rejected as unlicensed or claimed exhausted.
- Flickr: no official API key configured for this collection; no HTML scraping. Unspecified Hugging Face/Kaggle mirrors without verified original per-image rights were not used.

## Limits and replay

The 100–300 clean-new-photos goal is not reached for most priority classes. Steel versus aluminium and printed packaging versus shipping boxes remain hard to verify; uncertain images were dropped. Other classes with baseline F1 <0.75 were not expanded in this pass. New clothing is consumer photography of unworn garments, mostly on floors/beds or hangers, not evidence that the domain gap has been solved. Existing source-share caps must be reconsidered before any separate integration; especially, do not append this whole clothing inventory blindly.
Counts above are inventory counts, not new train/validation/test assignments. Exact scene distribution matching and model benefit are **unverified**. No accuracy claim is made.

Use `E:/cnntention-data/clean-env/Scripts/python.exe -X utf8 src/collect_external2.py` with `--stage collect --cap 100`, `--stage clothing --cap 280`, `--stage dedup`, `--stage sheets`, then review `decisions/external2_review.csv`, `--stage finalize`, and `--stage report`. The narrowed retry uses `--stage collect --cap 150 --labels tea_bags steel_food_cans cardboard_packaging --wait-backoff`. Dependencies: Python 3.11+, requests, numpy, Pillow, beautifulsoup4. HTML and image inputs are resumable; the blocked-category list and persisted backoff are honored. Run `src/test_collect_external2.py` for local-only checks. The existing training builder is deliberately not run.

Artifacts: `data/external/external2/`, `data/external/external2_manifest.csv`, `decisions/external2_review.csv`; full source/rejection/duplicate audit, protected hashes, robot evidence and verification in `data/external/external2_audit/`.
