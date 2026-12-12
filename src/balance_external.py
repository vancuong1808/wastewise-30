"""Preselect licensed RealWaste candidates and merge reviewed train-only additions.

Pool selection is a search aid, not a final label decision. Every selected pool image
passes ingest_external (including flips, leak guard and visual review) before merging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/cnntention-data/hf-cache")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import clean_waste30 as clean
import numpy as np
from ingest_external import write_rows
from PIL import Image


def pool(out, base, previous, defer_import=False, inputs=None):
    import torch
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    root = out / "source_cache" / "realwaste"
    paths = sorted(root.rglob("*.jpg"))
    assert paths, "Download RealWaste first"
    cache = out / "realwaste_pool_features.npy"
    index = out / "realwaste_pool_index.json"
    if cache.exists():
        assert json.loads(index.read_text()) == [p.relative_to(root).as_posix() for p in paths]
        x = np.load(cache).astype(np.float32)
    else:
        model, prep, dev, dtype = clean.load_clip()
        assert dev == "cuda"
        x = np.zeros((len(paths), 768), np.float32)

        def load(path):
            with Image.open(path) as im:
                return prep(im.convert("RGB"))

        with torch.inference_mode(), ThreadPoolExecutor(4) as executor:
            for s in range(0, len(paths), 16):
                batch = torch.stack(list(executor.map(load, paths[s : s + 16]))).to(dev, dtype)
                f = torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1)
                x[s : s + len(batch)] = f.cpu().numpy()
                if s % 320 == 0:
                    print(f"Pool embed {s + len(batch)}/{len(paths)}", flush=True)
        np.save(cache, x.astype(np.float16))
        index.write_text(
            json.dumps([p.relative_to(root).as_posix() for p in paths]), encoding="utf-8"
        )
        del model
        torch.cuda.empty_cache()
    manifest = clean.load_csv(base / "manifest.csv")
    kept = [r for r in manifest if r["decision"] in ("keep", "relabel")]
    prior = clean.load_csv(previous / "external_manifest.csv")
    ca = Counter(r["final_label"] for r in kept)
    cb = Counter(r["final_label"] for r in prior if r["decision"] in ("keep", "relabel"))
    needs = {c: max(0, min(350 - ca[c] - cb[c], ca[c] - cb[c])) for c in ca}
    raw = np.load(base / "clip_img.npy", mmap_mode="r")
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=2.0, max_iter=2000)
        clf.fit(
            raw[[int(r["id"]) for r in kept]].astype(np.float32), [r["final_label"] for r in kept]
        )
        probs = clf.predict_proba(x)
    source_classes = {
        "Cardboard": {"cardboard_boxes", "cardboard_packaging"},
        "Paper": {"office_paper", "newspaper", "magazines"},
        "Metal": {"aluminum_food_cans", "steel_food_cans"},
        "Textile Trash": {"clothing"},
        "Plastic": {c for c in ca if c.startswith(("plastic_", "styrofoam_"))},
    }
    oldsha = {r["sha256"] for r in prior}
    candidates = []
    for i, path in enumerate(paths):
        pred = str(clf.classes_[probs[i].argmax()])
        confidence = float(probs[i].max())
        if (
            needs.get(pred, 0) <= 0
            or pred not in source_classes[path.parent.name]
            or confidence < 0.25
        ):
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha in oldsha:
            continue
        candidates.append({"path": path, "label": pred, "confidence": confidence, "sha256": sha})
    selected, counts = [], Counter()
    for r in sorted(candidates, key=lambda r: -r["confidence"]):
        cap = max(30, min(300, needs[r["label"]] * 2))
        if counts[r["label"]] < cap:
            selected.append(r)
            counts[r["label"]] += 1
    write_rows(
        out / "realwaste_pool_selected.csv", [{**r, "path": str(r["path"])} for r in selected]
    )
    print(f"Preselected {len(selected)} RealWaste images: {dict(counts)}", flush=True)
    if defer_import:
        return
    # Run this stage after Commons collection, so there is a single provenance writer.
    inputs = inputs or out / "inputs"
    prov = (
        clean.load_csv(inputs / "external_provenance.csv")
        if (inputs / "external_provenance.csv").exists()
        else []
    )
    seen = {r["path"] for r in prov}
    # The recursive-tree API returns a tree SHA, not a commit SHA. Use the working
    # authors' main-branch permalink, with per-file and archive hashes for identity.
    commit = "main"
    for r in selected:
        path = r["path"]
        dest = inputs / "realwaste_balance" / path.parent.name / path.name
        rel = dest.relative_to(inputs).as_posix()
        if rel in seen:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        prov.append(
            {
                "path": rel,
                "source": "realwaste_balance",
                "source_ref": f"https://github.com/sam-single/realwaste/blob/{commit}/RealWaste/{path.parent.name}/{path.name}",
                "source_parent": path.name,
                "source_label": path.parent.name,
                "wastenet_label": r["label"],
                "license_note": "CC BY-NC-SA 4.0 (authors); UCI separately lists CC BY 4.0; research use",
                "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "author": "Sam Single; Saeid Iranmanesh; Raad Raad",
                "sha256": r["sha256"],
                "description": f"Original material label {path.parent.name}; provisional CLIP classifier selection {r['confidence']:.4f}; visual review required",
                "collection_query": "licensed RealWaste material pool",
                "download_url": "",
            }
        )
    write_rows(inputs / "external_provenance.csv", prov)
    write_rows(
        out / "realwaste_pool_selected.csv", [{**r, "path": str(r["path"])} for r in selected]
    )
    print(f"Preselected {len(selected)} RealWaste images: {dict(counts)}", flush=True)


def prepare(out, base, previous, batch, exclude):
    target = out / batch / "inputs"
    target.mkdir(parents=True, exist_ok=True)
    excluded = set()
    excluded_hashes = set()
    for name in exclude:
        old = clean.load_csv(out / name / "inputs" / "external_provenance.csv")
        excluded_hashes.update(r["sha256"] for r in old)
        excluded.update(
            r["source_ref"]
            for r in clean.load_csv(out / name / "inputs" / "external_provenance.csv")
        )
    rows = []
    for source in (
        out / "inputs",
        out / "openimages_inputs",
        out / "category_inputs",
        out / "openlabels_inputs",
        out / "clothing_inputs",
        out / "recovered_inputs",
    ):
        path = source / "external_provenance.csv"
        if not path.exists():
            continue
        for r in clean.load_csv(path):
            if r["source_ref"] in excluded or r["sha256"] in excluded_hashes:
                continue
            dest = target / r["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / r["path"], dest)
            rows.append(r)
    if rows:
        write_rows(target / "external_provenance.csv", rows)
    pool(out, base, previous, inputs=target)
    rows = clean.load_csv(target / "external_provenance.csv")
    rows = [
        r for r in rows if r["source_ref"] not in excluded and r["sha256"] not in excluded_hashes
    ]
    included = {r["path"] for r in rows}
    # Leave excluded candidate files outside the ingestion root, preserving audit evidence.
    for path in target.rglob("*.jpg"):
        if path.relative_to(target).as_posix() not in included:
            archive = out / batch / "excluded_inputs" / path.relative_to(target)
            archive.parent.mkdir(parents=True, exist_ok=True)
            path.replace(archive)
    write_rows(target / "external_provenance.csv", rows)
    print(f"Frozen {batch}: {len(rows)} candidates", flush=True)


def merge(out, base, previous, batches, report, target_total=400, clothing_exception=False):
    original = clean.load_csv(previous / "external_manifest.csv")
    current = clean.load_csv(base / "manifest.csv")
    clean.save_csv(out / "alistairking_final_snapshot.csv", current)
    raw_kept = [r for r in current if r["decision"] in ("keep", "relabel")]
    ca = Counter(r["final_label"] for r in raw_kept)
    original_kept = [r for r in original if r["decision"] in ("keep", "relabel")]
    cb = Counter(r["final_label"] for r in original_kept)
    fresh = []
    next_id = max(int(r["id"]) for r in original) + 1
    for batch in batches:
        audit = out / batch / "audit"
        rows = clean.load_csv(audit / "external_manifest.csv")
        provenance = {
            r["path"]: r for r in clean.load_csv(out / batch / "inputs" / "external_provenance.csv")
        }
        reviewed = {r["id"] for r in clean.load_csv(audit / "review.csv")}
        candidates = clean.load_csv(audit / "candidates.csv")
        assert all(r["id"] in reviewed for r in candidates)
        for r in rows:
            # Repair old tree-SHA source URLs without changing image identity.
            if r["source"] == "realwaste_balance":
                source = provenance[r["input_path"]]
                p = Path(source["path"])
                r["source_ref"] = (
                    f"https://github.com/sam-single/realwaste/blob/main/RealWaste/{p.parts[-2]}/{p.parts[-1]}"
                )
            r["batch_id"] = batch
            r["batch_local_id"] = r["id"]
            r["id"] = str(next_id)
            next_id += 1
            r["group_id"] = f"{batch}_{r['group_id']}"
            if r["path"]:
                r["path"] = (audit / r["path"]).relative_to(previous).as_posix()
            r["provenance_manifest"] = str(out / batch / "inputs" / "external_provenance.csv")
            r["review_evidence"] = (
                str(audit / "review.csv") if r["batch_local_id"] in reviewed else ""
            )
            fresh.append(r)
    # Use the current cleaner's shared uniform-backdrop rule for BOTH rounds.
    # Its cache stays in the external audit directory, never in clean/.
    scene_dir = out / "scene_proxy"
    scene_dir.mkdir(exist_ok=True)
    all_rows = original + fresh
    scene_rows = [r for r in all_rows if r["path"]]
    scene_stats = clean.compute_scene_stats(previous, scene_dir, scene_rows)
    for r in scene_rows:
        uniform, corners = scene_stats[r["id"]]
        r["border_unif"], r["corner_match"] = uniform, corners
        r["scene"] = (
            "studio"
            if (uniform >= 0.55 and corners >= 2) or float(r.get("white_border") or 0) >= 0.6
            else "scene"
        )

    def studio_like(r):
        return r.get("scene") == "studio"

    eligible = defaultdict(list)
    for r in fresh:
        if r["decision"] in ("keep", "relabel"):
            if not all(r.get(k) for k in ("license_note", "license_url", "author", "sha256")):
                r.update(decision="drop", reason="incomplete_provenance", split_policy="")
                continue
            eligible[r["final_label"]].append(r)
    selected_ids = set()
    for c in sorted(ca):
        desired_total = 350 if c == "clothing" and clothing_exception else target_total
        external_limit = (
            max(3 * ca[c], 350 - ca[c]) if c == "clothing" and clothing_exception else ca[c]
        )
        quota = max(0, min(desired_total - ca[c] - cb[c], external_limit - cb[c]))
        candidates = eligible[c]

        def quality(r):
            return (float(r.get("p_given") or 0), float(r["sharpness"]), float(r["brightness"]))

        studio = sorted(
            [r for r in candidates if studio_like(r)],
            key=quality,
            reverse=True,
        )
        field = sorted(
            [r for r in candidates if not studio_like(r)],
            key=quality,
            reverse=True,
        )
        n = min(quota, len(candidates))
        old_studio = sum(studio_like(r) for r in original_kept if r["final_label"] == c)
        desired = max(0, int(np.ceil(0.5 * (cb[c] + n))) - old_studio)
        picked = studio[: min(n, desired)]
        picked += field[: n - len(picked)]
        chosen = {r["id"] for r in picked}
        picked += [r for r in studio if r["id"] not in chosen][: n - len(picked)]
        selected_ids.update(r["id"] for r in picked)
    # Global scene/brightness guards keep the previous external-domain gap from worsening.
    baseline_brightness = np.mean([float(r["brightness"]) for r in original_kept])
    baseline_studio = np.mean([studio_like(r) for r in original_kept])
    guard_drops = {}

    def alive():
        return original_kept + [r for r in fresh if r["id"] in selected_ids]

    # Improve brightness within each class/style stratum before excluding any image.
    # This preserves class totals, source images and the requested scene/studio mix.
    while selected_ids and np.mean([float(r["brightness"]) for r in alive()]) < baseline_brightness:
        swaps = []
        for rr in eligible.values():
            for scene in (True, False):
                chosen = [r for r in rr if r["id"] in selected_ids and studio_like(r) == scene]
                unused = [r for r in rr if r["id"] not in selected_ids and studio_like(r) == scene]
                if chosen and unused:
                    dark = min(chosen, key=lambda r: float(r["brightness"]))
                    bright = max(unused, key=lambda r: float(r["brightness"]))
                    gain = float(bright["brightness"]) - float(dark["brightness"])
                    if gain > 0:
                        swaps.append((gain, dark, bright))
        if not swaps:
            break
        _, dark, bright = max(swaps, key=lambda t: t[0])
        selected_ids.remove(dark["id"])
        selected_ids.add(bright["id"])

    while selected_ids and np.mean([float(r["brightness"]) for r in alive()]) < baseline_brightness:
        removable = [
            r
            for r in fresh
            if r["id"] in selected_ids
            and not (clothing_exception and r["final_label"] == "clothing")
        ]
        if not removable:
            break
        darkest = min(removable, key=lambda r: float(r["brightness"]))
        selected_ids.remove(darkest["id"])
        guard_drops[darkest["id"]] = "brightness_guard"
    while selected_ids and np.mean([studio_like(r) for r in alive()]) < baseline_studio:
        field = [
            r
            for r in fresh
            if r["id"] in selected_ids
            and not studio_like(r)
            and not (clothing_exception and r["final_label"] == "clothing")
        ]
        if not field:
            break
        r = min(field, key=lambda r: float(r["brightness"]))
        selected_ids.remove(r["id"])
        guard_drops[r["id"]] = "scene_mix_guard"
    for r in fresh:
        if r["decision"] in ("keep", "relabel") and r["id"] not in selected_ids:
            r.update(
                decision="drop",
                reason=guard_drops.get(r["id"], "balance_target_or_external_cap"),
                split_policy="",
            )
    combined = original + fresh
    accepted = [r for r in combined if r["decision"] in ("keep", "relabel")]
    newly = [r for r in fresh if r["decision"] in ("keep", "relabel")]
    cc = Counter(r["final_label"] for r in accepted)
    cn = Counter(r["final_label"] for r in newly)
    for c in ca:
        desired_total = 350 if c == "clothing" and clothing_exception else target_total
        if c == "clothing" and clothing_exception:
            assert cc[c] <= max(3 * ca[c], 350 - ca[c])
        else:
            assert cc[c] <= ca[c], f"External share exceeds 50%: {c}"
        assert ca[c] + cb[c] < desired_total or cn[c] == 0, (
            f"Added to a class already at target: {c}"
        )
        assert ca[c] + cc[c] <= desired_total or cn[c] == 0
    assert all(r["split_policy"] == "train_only" for r in accepted)
    assert len({r["group_id"] for r in accepted}) == len(accepted)
    for r in newly:
        with Image.open(previous / r["path"]) as im:
            assert im.size == (256, 256) and im.format == "PNG"
        assert r["license_note"] and r["license_url"] and r["author"] and r["sha256"]
    target = previous / "external_manifest_v2.csv"
    write_rows(target, combined)
    write_rows(out / "balancing_decisions.csv", fresh)
    counts = [
        {
            "label": c,
            "alistairking": ca[c],
            "external_before": cb[c],
            "new": cn[c],
            "external_after": cc[c],
            "total_before": ca[c] + cb[c],
            "total_after": ca[c] + cc[c],
            "external_share": cc[c] / (ca[c] + cc[c]),
            "shortfall": max(0, 350 - ca[c] - cc[c]),
            "cap_binds": int(ca[c] < 175 and c != "clothing"),
            "target_shortfall": max(
                0, (350 if c == "clothing" and clothing_exception else target_total) - ca[c] - cc[c]
            ),
            "clothing_exception": int(c == "clothing" and clothing_exception),
        }
        for c in sorted(ca)
    ]
    write_rows(out / "balance_counts.csv", counts)

    def stats(rr):
        return (
            float(np.mean([float(r["brightness"]) for r in rr])) if rr else 0.0,
            float(np.mean([studio_like(r) for r in rr])) if rr else 0.0,
        )

    bright_before, studio_before = stats(original_kept)
    bright_after, studio_after = stats(accepted)
    rereview_path = out / "claude_rereview_batch3_5.csv"
    rereview_lines = []
    if rereview_path.exists():
        corrections = clean.load_csv(rereview_path)
        by_id = {r["id"]: r for r in combined}
        accepted_hashes = {r["sha256"] for r in accepted}
        for correction in corrections:
            row = by_id[correction["id"]]
            assert row["batch_id"] == correction["batch_id"]
            assert int(row["batch_local_id"]) == float(correction["batch_local_id"])
            if correction["decision"] == "drop":
                assert row["decision"] == "drop" and row["sha256"] not in accepted_hashes
            else:
                assert row["final_label"] == correction["new_label"]
            assert row["reviewer"] == "claude" and row["reason"] == correction["reason"]
        rereview_lines = [
            "### Claude correction of batches3 and5",
            "",
            f"Applied `{rereview_path.as_posix()}`: {sum(r['decision'] == 'drop' for r in corrections)} drops and {sum(r['decision'] == 'relabel' for r in corrections)} relabel. ID3010 (batch3 local97) is newspaper (El Espectador). Exact CSV reasons and reviewer=claude are recorded in the batch audits and final manifests. All listed drops are excluded by ID and original SHA-256, including after surplus backfill. No scan/score rerun, collection or downloads were performed for this correction; finalize/verify and merge were rerun. Prior review CSVs and the pre-correction merged manifest are preserved under the external audit directory.",
            "",
        ]
    lines = [
        "## Balancing round",
        "",
        *rereview_lines,
        f"The v2 manifest is `{target.as_posix()}`. The original manifest remains the first-round audit. This round screened {len(fresh)} candidates and added **{len(newly)}** reviewed images, bringing accepted external images to **{len(accepted)}**. Every accepted image is train-only.",
        "",
        f"Before/after below use the same final alistairking snapshot, read at merge time. The updated aim is {target_total} per class, minimum 350, and >10,000 distinct real photos overall. There are **{len(raw_kept) + len(accepted)}** accepted images in total. No augmented copies are stored. Classes already at {target_total} receive no new images. External images are train-only; validation/test remain alistairking-only.",
        "",
        "**Deliberate user-approved clothing exception:** clothing may exceed the 50% external cap to reach approximately 350 (about 75% external). With 85 base images, exactly 350 requires 265 external images, or 75.7%. The final table uses live counts and states the actual share. Every other class retains the 50% cap. Consequently, a class with fewer than 175 base images cannot reach the 350 minimum under the approved rules; this is reported rather than hidden or overridden."
        if clothing_exception
        else "Every class retains the 50% external cap.",
        "",
        "| Class | Alistairking | External before | Total before | New | Total after | External share after | Shortfall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in counts:
        lines.append(
            f"| {r['label']} | {r['alistairking']} | {r['external_before']} | {r['total_before']} | {r['new']} | {r['total_after']} | {100 * r['external_share']:.1f}% | {r['shortfall']} |"
        )
    lines += ["", "### Remaining deficits and caps", ""]
    for r in counts:
        if r["shortfall"]:
            why = (
                "The 50% cap binds (alistairking count below 175)."
                if r["cap_binds"] and cc[r["label"]] == ca[r["label"]]
                else "Insufficient accepted, nonduplicate, clearly licensed candidates matching this narrow class."
            )
            if r["cap_binds"] and cc[r["label"]] < ca[r["label"]]:
                why += (
                    f" The external cap also limits its attainable total to {2 * ca[r['label']]}."
                )
            guarded = sum(
                x["final_label"] == r["label"] and x["reason"] in ("brightness_guard", "scene_mix_guard")
                for x in fresh
            )
            if guarded:
                why += f" {guarded} otherwise eligible candidates were excluded by the brightness/scene guards."
            lines.append(
                f"- `{r['label']}`: {r['total_after']} total, {r['shortfall']} short. {why}"
            )
    lines += [
        "",
        "Collection status: the total-image target and clothing350 target are reached; the minimum350 for every class remains unmet. Commons downloading returned HTTP429 with Retry-After600 seconds; the owned download job was stopped to honor that backoff, with all committed candidates audited. The metadata API still returned200. Evidence: `balance/commons_download_check.json`, `commons_connection_check.json`, `commons_backoff.json`. This is a collection blocker, not evidence that the categories or openly licensed sources are exhausted. No host or identity switching was used. The45 historical orphan downloads were recovered solely from exact cached Commons page IDs and complete licence/author metadata into `recovered_inputs`; no guessed provenance was admitted.",
        "",
        "### Sources, licences and review",
        "",
        "| Source | Candidates | New accepted | Flagged reviewed | Unflagged reviewed / unflagged | Licence |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for source in sorted({r["source"] for r in fresh}):
        rr = [r for r in fresh if r["source"] == source]
        unflag = [r for r in rr if not r["flags"] and r["path"]]
        lines.append(
            f"| {source} | {len(rr)} | {sum(r['decision'] in ('keep', 'relabel') for r in rr)} | {sum(bool(r['flags']) and bool(r['review_evidence']) for r in rr)} | {sum(bool(r['review_evidence']) for r in unflag)} / {len(unflag)} | "
            + "; ".join(sorted({r["license_note"] for r in rr}))
            + " |"
        )
    lines += [
        "",
        "Commons: per-file CC0/CC BY/CC BY-SA license URLs and authors were read from the API; other licences were rejected. [Commons licensing](https://commons.wikimedia.org/wiki/Commons:Licensing).",
        "",
        "Provenance scope: all newly accepted balancing rows require a source reference, author, licence note, licence URL and original SHA-256. The 916 original user-curated WasteNet rows are preserved with their supplied dataset research-use notes; 855 of those legacy accepted rows have no licence URL and 853 have no author in the supplied provenance. This round does not invent those missing fields or claim to have newly verified those legacy licences. The merged verification JSON records this distinction.",
        "",
        "RealWaste: [UCI lists CC BY 4.0](https://archive.ics.uci.edu/dataset/908/realwaste), but [the authors specify CC BY-NC-SA 4.0](https://github.com/sam-single/realwaste). These additions retain the stricter noncommercial/share-alike research terms. Raw authorship and the downloaded archive hash are recorded.",
        "",
        "Open Images: only image records listing CC BY 2.0 with an author were admitted; annotations are CC BY 4.0. The boxed source uses largest tin-can crops; the image-level source uses full photos with human-positive labels. Parent metadata and any box coordinates are retained per image. [Official image licences](https://storage.googleapis.com/openimages/web/factsfigures_v7.html), [metadata and downloads](https://storage.googleapis.com/openimages/web/download_v7.html). Source labels are provisional, not evidence of material composition.",
        "",
        "Clothing: [Kaggle agrigorev/clothing-dataset-full](https://www.kaggle.com/datasets/agrigorev/clothing-dataset-full) authenticated dataset metadata specifies CC0-1.0, consistent with the [author's CC0 release](https://github.com/alexeygrigorev/clothing-dataset). Evidence is saved under `external/sources/clothing-dataset-full/` (dataset-metadata.json, images.csv, author_README.md). The author mirror supplies the same photo UUIDs at adequate resolution; one image per UUID is imported, with contributor sender_id and curator recorded per image. Full-size/resized variants are never counted twice. Batch4 was prepared only after batch3 finalized and merged, and excluded batches1-3 by source reference and SHA before the full image leak guard.",
        "",
        "All deliverable new candidates were visually reviewed, including unflagged candidates (the separate random sample is marked in scored.csv). Garments flat, hung, on a mannequin or piled are allowed under the updated task; people modelling outfits, empty donation bins, diagrams, templates, foil trays and kitchen pans are excluded. The newer real-photo-only requirement excludes known renders. Hard duplicate exclusions cannot be overridden by review.",
        "",
        "### Drops and duplicate guard",
        "",
        "| Source | Drop reason | Rows |",
        "|---|---|---:|",
    ]
    reasons = Counter(
        (r["source"], r["reason"].split(":")[0]) for r in fresh if r["decision"] == "drop"
    )
    for (s, reason), n in sorted(reasons.items()):
        lines.append(f"| {s} | {reason} | {n} |")
    rawpairs = sum(
        len(clean.load_csv(out / b / "audit" / "alistairking_matches.csv")) for b in batches
    )
    prevpairs = sum(
        len(clean.load_csv(out / b / "audit" / "previous_external_matches.csv")) for b in batches
    )
    lines += [
        "",
        f"Confirmed external/raw matching pairs: {rawpairs}. Confirmed matches to earlier external images (including earlier balancing batches): {prevpairs}. All 15,000 raw alistairking images and all earlier external images were checked, regardless of their keep/drop decision, with cosine >=0.93 and gray correlation >=0.97 including flips. Exact input SHA matches are excluded too. Within-batch duplicate groups retain a single representative; identifiers are namespaced across batches.",
        "",
        "### Brightness and scene mix by class",
        "",
        f"External mean brightness: **{bright_before:.1f} -> {bright_after:.1f}**; uniform-backdrop studio proxy: **{100 * studio_before:.1f}% -> {100 * studio_after:.1f}%**. Selection aims for a mixture of scene and studio candidates per class, with global guards preventing either external-domain gap from worsening. This uses the cleaner's updated rule for both rounds: border uniformity >=0.55 with >=2 matching corners, or white-border >=0.6. Unlike the earlier white-only proxy, this recognizes neutral gray/blue/black backgrounds. It is a composition proxy, not a semantic annotation: authentic RealWaste landfill-floor photos may also have uniform backgrounds. Source provenance still identifies these as field captures. Per-class all-data statistics use the same rule, including the current alistairking scene fields.",
        "",
        "| Class | External brightness before | External brightness after | External studio before | External studio after | All-data brightness after | All-data studio after |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in sorted(ca):
        bb, sb = stats([r for r in original_kept if r["final_label"] == c])
        ba, sa = stats([r for r in accepted if r["final_label"] == c])
        bt, st = stats([r for r in accepted + raw_kept if r["final_label"] == c])
        lines.append(
            f"| {c} | {bb:.1f} | {ba:.1f} | {100 * sb:.1f}% | {100 * sa:.1f}% | {bt:.1f} | {100 * st:.1f}% |"
        )
    lines += [
        "",
        "All classes except the deliberate clothing exception keep the 50% cap. Shares cannot be equalized exactly while satisfying fixed class counts and caps. Use fixed group-disjoint alistairking validation/test data and report class and scene metrics. The specified correlation rule can miss materially cropped or watermarked copies; it is not proof of zero residual visual overlap.",
        "",
        "Reproduction: `collect_external.py` (cached source collection), `balance_external.py --stage prepare` (immutable batches), `ingest_external.py --against-external ... --review-all` (CUDA features, scoring and review sheets), finalize/verify, then `balance_external.py --stage merge`. Audit evidence lives under `E:/wastewise-30/data/external/balance/`; per-image final decisions are in `balancing_decisions.csv`. No alistairking source or cleaner output was modified.",
    ]
    prior_text = report.read_text(encoding="utf-8").split("\n## Balancing round")[0].rstrip()
    prior_lines = prior_text.splitlines()
    prior_lines = [line for line in prior_lines if not line.startswith("Current result (")]
    current_status = (
        f"Current result (latest merge): **{len(raw_kept) + len(accepted):,} accepted images total = "
        f"{len(raw_kept):,} alistairking + {len(accepted):,} external**. "
        f"Active manifest: `{target.as_posix()}`. "
        f"{sum(bool(r['shortfall']) for r in counts)}/30 classes remain below350. "
        "See Balancing round for current counts and the Claude corrections; the original audit below is historical."
    )
    prior_lines[1:1] = ["", current_status]
    prior_text = "\n".join(prior_lines).rstrip()
    report.write_text(prior_text + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "new_candidates": len(fresh),
        "new_accepted": len(newly),
        "accepted_external_total": len(accepted),
        "total_real_images": len(raw_kept) + len(accepted),
        "target_per_class": target_total,
        "clothing_exception_approved": clothing_exception,
        "classes_at_least_350": sum(ca[c] + cc[c] >= 350 for c in ca),
        "counts": counts,
        "brightness_before": bright_before,
        "brightness_after": bright_after,
        "studio_before": studio_before,
        "studio_after": studio_after,
        "manifest": str(target),
    }
    (out / "balance_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "counts"}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("E:/wastewise-30/data/external/balance"))
    p.add_argument("--base", type=Path, default=Path("E:/wastewise-30/data/clean"))
    p.add_argument("--previous", type=Path, default=Path("E:/wastewise-30/data/external"))
    p.add_argument("--stage", choices=("pool", "prepare", "merge"), default="pool")
    p.add_argument("--batch", default="batch1")
    p.add_argument("--exclude-batch", action="append", default=[])
    p.add_argument("--defer-import", action="store_true")
    p.add_argument("--batches", nargs="+", default=["batch1", "batch2"])
    p.add_argument("--report", type=Path, default=Path("docs/external-data.md"))
    p.add_argument("--target-total", type=int, default=400)
    p.add_argument("--clothing-exception", action="store_true")
    a = p.parse_args()
    if a.stage == "pool":
        pool(a.out, a.base, a.previous, a.defer_import)
    elif a.stage == "prepare":
        prepare(a.out, a.base, a.previous, a.batch, a.exclude_batch)
    else:
        merge(a.out, a.base, a.previous, a.batches, a.report, a.target_total, a.clothing_exception)


if __name__ == "__main__":
    main()
