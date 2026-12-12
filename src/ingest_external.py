"""Audit WasteNet external additions; all accepted images are strictly train-only.

Run with the CUDA clean-env interpreter. Stages are resumable; finalize requires an
explicit review.csv decision for every flagged, readable, non-tiny image.
Never writes to the source dataset or the alistairking cleaning directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/cnntention-data/hf-cache")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import clean_waste30 as clean
import numpy as np
from PIL import Image, ImageOps


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    clean.save_csv(path, rows, fields or ["id", "decision", "reason"])


def scan(root, out):
    provenance = clean.load_csv(root / "external_provenance.csv")
    sources = {r["source"] for r in provenance}
    files = {
        p.relative_to(root).as_posix()
        for s in sources
        for p in (root / s).rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    }
    assert files == {r["path"] for r in provenance}, "Provenance/image inventory mismatch"
    assert len(files) == len(provenance), "Duplicate provenance paths"
    rows, thumbs, originals = [], [], []
    for i, p in enumerate(sorted(provenance, key=lambda r: r["path"])):
        src = root / p["path"]
        r = {
            "id": str(i),
            "input_path": p["path"],
            "path": "",
            "source": p["source"],
            "source_ref": p["source_ref"],
            "source_title": p.get("source_label", ""),
            "description": p.get("description", ""),
            "license_note": p["license_note"],
            "author": p["author"],
            "license_url": p["license_url"],
            "label": p["wastenet_label"],
            "final_label": p["wastenet_label"],
            "decision": "keep",
            "reason": "",
            "flags": "",
            "group_id": f"external_{i}",
            "readable": "0",
            "width": "",
            "height": "",
            "brightness": "",
            "sharpness": "",
            "p_given": "",
            "pred": "",
            "p_absent": "",
            "p_offtopic": "",
            "p_illustration": "",
            "nearest_alistairking_id": "",
            "nearest_corr": "",
            "split_policy": "",
        }
        r["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
        assert not p.get("sha256") or p["sha256"] == r["sha256"], f"Hash mismatch: {src}"
        thumb = original = np.zeros((64, 64), np.uint8)
        try:
            with Image.open(src) as im:
                r.update(width=im.width, height=im.height, format=im.format)
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            r["readable"] = "1"
            original = np.asarray(rgb.convert("L").resize((64, 64), Image.Resampling.BILINEAR))
            if min(rgb.size) < 96:
                r.update(decision="drop", reason="tiny")
                meta, _ = clean.scan_one((i, root, src))
                for key in ("brightness", "sharpness", "contrast", "white_border", "pixel_sha256"):
                    r[key] = meta[key]
            else:
                # ImageOps.fit uses aspect-preserving resize and a centered crop, never a stretch.
                rgb = ImageOps.fit(rgb, (256, 256), Image.Resampling.LANCZOS, centering=(0.5, 0.5))
                dest = out / "images" / r["label"] / f"{r['source']}_{i:04d}.png"
                dest.parent.mkdir(parents=True, exist_ok=True)
                rgb.save(dest)
                meta, thumb = clean.scan_one((i, out / "images", dest))
                for key in ("brightness", "sharpness", "contrast", "white_border", "pixel_sha256"):
                    r[key] = meta[key]
                r["path"] = dest.relative_to(out).as_posix()
        except (OSError, ValueError) as e:
            r.update(decision="drop", reason="unreadable", error=str(e))
        rows.append(r)
        thumbs.append(thumb)
        originals.append(original)
    write_rows(out / "scan.csv", rows)
    np.save(out / "thumbs64.npy", np.stack(thumbs))
    np.save(out / "original_thumbs64.npy", np.stack(originals))
    print(f"Scanned {len(rows)} images", flush=True)


def embed(out, base, batch):
    import open_clip
    import torch

    rows = clean.load_csv(out / "scan.csv")
    model, prep, dev, dtype = clean.load_clip()
    assert dev == "cuda", "This run requires the authorized CUDA GPU"
    features = np.zeros((len(rows), 768), np.float16)
    flips = np.zeros_like(features)
    valid = [r for r in rows if r["path"]]
    with torch.inference_mode():
        for s in range(0, len(valid), batch):
            chunk = valid[s : s + batch]
            images = [Image.open(out / r["path"]).convert("RGB") for r in chunk]
            # Separate forwards keep the actual GPU batch <=16, including flipped views.
            for flip, target in ((False, features), (True, flips)):
                x = torch.stack([prep(ImageOps.mirror(im) if flip else im) for im in images]).to(
                    dev, dtype
                )
                f = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
                target[[int(r["id"]) for r in chunk]] = f.cpu().numpy().astype(np.float16)
            if s % (batch * 10) == 0:
                print(f"Embed {s + len(chunk)}/{len(valid)}", flush=True)
        tok = open_clip.get_tokenizer(clean.CLIP_MODEL[0])
        prompts = list(clean.DISTRACTORS + clean.DISTRACTORS_EXT)
        texts = []
        for s in range(0, len(prompts), batch):
            t = model.encode_text(tok(prompts[s : s + batch]).to(dev)).float()
            texts.append(torch.nn.functional.normalize(t, dim=-1).cpu().numpy())
        if hasattr(clean, "DISTRACTORS_CLOTHING"):
            t = model.encode_text(tok(list(clean.DISTRACTORS_CLOTHING)).to(dev)).float()
            np.save(
                out / "distractor_clothing_text.npy",
                torch.nn.functional.normalize(t, dim=-1).cpu().numpy(),
            )
    np.save(out / "clip_img.npy", features)
    np.save(out / "clip_img_flip.npy", flips)
    np.save(out / "distractor_text.npy", np.concatenate(texts))
    shutil.copyfile(base / "clip_text.npz", out / "clip_text.npz")
    (out / "scoring_rules.json").write_text(
        json.dumps(
            {
                "clean_script_sha256": hashlib.sha256(
                    Path(clean.__file__).read_bytes()
                ).hexdigest(),
                "distractors": prompts,
                "base_distractor_count": len(clean.DISTRACTORS),
                "clip_model": clean.CLIP_MODEL,
                "thresholds": {
                    k: getattr(clean, k)
                    for k in (
                        "ABSENT_DROP",
                        "ABSENT_SOFT",
                        "ILLU_DROP",
                        "ILLU_FLAG",
                        "OFFTOPIC_DROP",
                        "OFFTOPIC_FLAG",
                    )
                },
                "people_ok": sorted(clean.PEOPLE_OK),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def dedup(out, base, against_external_roots=None):
    rows = clean.load_csv(out / "scan.csv")
    x = np.load(out / "clip_img.npy").astype(np.float32)
    xf = np.load(out / "clip_img_flip.npy").astype(np.float32)
    raw = np.load(base / "clip_img.npy", mmap_mode="r")
    rawf = np.load(base / "clip_img_flip.npy", mmap_mode="r")
    rawrows = clean.load_csv(base / "scan.csv")
    assert len(rawrows) == len(raw) == 15000
    assert all(int(r["id"]) == i for i, r in enumerate(rawrows))
    z = clean.norm_rows(np.load(out / "thumbs64.npy").reshape(len(rows), -1))
    zo = clean.norm_rows(np.load(out / "original_thumbs64.npy").reshape(len(rows), -1))
    zf = clean.norm_rows(np.load(out / "thumbs64.npy")[:, :, ::-1].reshape(len(rows), -1))
    rz = clean.norm_rows(np.load(base / "thumbs64.npy").reshape(len(raw), -1))
    uf, pairs, matches = clean.UnionFind(len(rows)), [], []
    hashes = defaultdict(list)
    for r in rows:
        if r.get("pixel_sha256"):
            hashes[r["pixel_sha256"]].append(int(r["id"]))
    for ids in hashes.values():
        for j in ids[1:]:
            uf.union(ids[0], j)
            pairs.append({"a": ids[0], "b": j, "cos": 1.0, "corr": 1.0, "kind": "exact"})
    for s in range(0, len(rows), 64):
        sim = np.maximum(x[s : s + 64] @ x.T, x[s : s + 64] @ xf.T)
        for ii, j in zip(*np.nonzero(sim >= 0.93), strict=True):
            i = s + int(ii)
            j = int(j)
            if j <= i:
                continue
            corr = max(float(z[i] @ z[j]), float(z[i] @ zf[j]))
            if corr >= 0.97:
                uf.union(i, j)
                pairs.append(
                    {"a": i, "b": j, "cos": float(sim[ii, j]), "corr": corr, "kind": "near"}
                )
    # Stream raw feature blocks to avoid loading two full fp32 matrices at once.
    best_cos = np.full(len(rows), -1.0, np.float32)
    for s in range(0, len(raw), 512):
        sim = np.maximum(
            x @ raw[s : s + 512].astype(np.float32).T, x @ rawf[s : s + 512].astype(np.float32).T
        )
        for i in range(len(rows)):
            j = int(sim[i].argmax())
            if sim[i, j] > best_cos[i]:
                best_cos[i] = sim[i, j]
                rows[i]["nearest_alistairking_id"] = str(s + j)
        for i, jj in zip(*np.nonzero(sim >= 0.93), strict=True):
            j = s + int(jj)
            # Verify both the delivered crop and original field of view; include horizontal flips.
            rr = rz[j].reshape(64, 64)[:, ::-1].reshape(-1)
            corr = max(
                float(z[i] @ rz[j]), float(z[i] @ rr), float(zo[i] @ rz[j]), float(zo[i] @ rr)
            )
            if corr >= 0.97:
                matches.append(
                    {"id": int(i), "alistairking_id": j, "cos": float(sim[i, jj]), "corr": corr}
                )
    for r in rows:
        i = int(r["id"])
        if not r["path"]:
            r.update(nearest_alistairking_id="", nearest_cos="", nearest_corr="")
            continue
        j = int(r["nearest_alistairking_id"])
        rr = rz[j].reshape(64, 64)[:, ::-1].reshape(-1)
        r.update(
            group_id=f"external_{uf.find(i)}",
            nearest_cos=float(best_cos[i]),
            nearest_corr=max(
                float(z[i] @ rz[j]), float(z[i] @ rr), float(zo[i] @ rz[j]), float(zo[i] @ rr)
            ),
        )
    # A match anywhere in an external duplicate group excludes that whole group.
    matched = {uf.find(m["id"]) for m in matches}
    for r in rows:
        if uf.find(int(r["id"])) in matched:
            r.update(decision="drop", reason="duplicate_alistairking")
            own = [m for m in matches if uf.find(m["id"]) == uf.find(int(r["id"]))]
            hit = max(own, key=lambda m: m["corr"])
            r.update(matched_alistairking_id=hit["alistairking_id"], matched_corr=hit["corr"])
    write_rows(out / "dedup.csv", rows)
    write_rows(out / "duplicate_pairs.csv", pairs)
    write_rows(out / "alistairking_matches.csv", matches)
    print(f"Dedup: {len(pairs)} external pairs, {len(matches)} raw matches", flush=True)
    all_previous_hits = []
    for against_external in against_external_roots or []:
        prior = clean.load_csv(against_external / "scan.csv")
        px = np.load(against_external / "clip_img.npy").astype(np.float32)
        pxf = np.load(against_external / "clip_img_flip.npy").astype(np.float32)
        pz = clean.norm_rows(np.load(against_external / "thumbs64.npy").reshape(len(prior), -1))
        pzo = clean.norm_rows(
            np.load(against_external / "original_thumbs64.npy").reshape(len(prior), -1)
        )
        by_hash = {r.get("sha256", r.get("file_sha256")): r["id"] for r in prior}
        hits = []
        for s in range(0, len(rows), 64):
            sim = np.maximum(x[s : s + 64] @ px.T, x[s : s + 64] @ pxf.T)
            for ii, j in zip(*np.nonzero(sim >= 0.93), strict=True):
                i = s + int(ii)
                corr = max(
                    float(a @ b)
                    for a in (z[i], zo[i])
                    for b in (
                        pz[j],
                        pzo[j],
                        pz[j].reshape(64, 64)[:, ::-1].reshape(-1),
                        pzo[j].reshape(64, 64)[:, ::-1].reshape(-1),
                    )
                )
                if corr >= 0.97:
                    hits.append(
                        {"id": i, "previous_id": int(j), "cos": float(sim[ii, j]), "corr": corr}
                    )
        for r in rows:
            if r["sha256"] in by_hash:
                hits.append(
                    {
                        "id": int(r["id"]),
                        "previous_id": by_hash[r["sha256"]],
                        "cos": 1.0,
                        "corr": 1.0,
                    }
                )
        groups = {rows[int(h["id"])]["group_id"] for h in hits}
        for r in rows:
            if r["group_id"] in groups and r["reason"] != "duplicate_alistairking":
                r.update(decision="drop", reason="duplicate_previous_external")
        for hit in hits:
            hit["previous_root"] = str(against_external)
        all_previous_hits.extend(hits)
        write_rows(out / "previous_external_matches.csv", all_previous_hits)
        write_rows(out / "dedup.csv", rows)
        print(f"Prior external guard: {len(hits)} matches", flush=True)


def score(out, base, review_all=False):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    rows = clean.load_csv(out / "dedup.csv")
    manifest = clean.load_csv(base / "manifest.csv")
    shutil.copyfile(base / "manifest.csv", out / "alistairking_manifest_snapshot.csv")
    kept = [r for r in manifest if r["decision"] in ("keep", "relabel")]
    t = np.load(out / "clip_text.npz")
    classes = list(t["classes"])
    raw = np.load(base / "clip_img.npy", mmap_mode="r")
    x = np.load(out / "clip_img.npy").astype(np.float32)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=2.0, max_iter=2000)
        clf.fit(
            raw[[int(r["id"]) for r in kept]].astype(np.float32), [r["final_label"] for r in kept]
        )
        probs = clf.predict_proba(x)
    y = np.array([classes.index(r["label"]) for r in rows])
    s = float(t["logit_scale"]) * x @ t["content"].T
    names = list(t["content_names"])

    def sigmoid(v):
        return 1 / (1 + np.exp(-np.clip(v, -80, 80)))

    ill = sigmoid(s[:, names.index("illustration")] - s[:, names.index("photo")])
    absent = sigmoid(
        s[:, names.index("absent")] - float(t["logit_scale"]) * (x * t["cls"][y]).sum(1)
    )
    rules = json.loads((out / "scoring_rules.json").read_text())
    assert rules["distractors"] == list(clean.DISTRACTORS + clean.DISTRACTORS_EXT), (
        "Rules changed: rerun embed"
    )
    rules["scoring_clean_script_sha256"] = hashlib.sha256(
        Path(clean.__file__).read_bytes()
    ).hexdigest()
    rules["thresholds"] = {k: getattr(clean, k) for k in rules["thresholds"]}
    rules["people_ok"] = sorted(clean.PEOPLE_OK)
    (out / "scoring_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")
    off_scores = clean.offtopic_scores(out, x, y)
    off, ext = off_scores[:2]
    for i, r in enumerate(rows):
        if not r["path"]:
            r["flags"] = r["reason"]
            continue
        p = probs[i]
        pred = str(clf.classes_[p.argmax()])
        r.update(
            p_given=float(p[list(clf.classes_).index(r["label"])]),
            pred=pred,
            p_pred=float(p.max()),
            p_absent=float(absent[i]),
            p_illustration=float(ill[i]),
            p_offtopic=float(off[i]),
            p_offtopic_ext=float(ext[i]),
            cl_issue="1" if pred != r["label"] else "0",
            cl_suggest=pred,
        )
        if len(off_scores) > 2:
            r["p_offtopic_clothing"] = float(off_scores[2][i])
        flags = clean.flags_for(r) if r["path"] else [r["reason"]]
        if r["reason"] == "duplicate_alistairking":
            flags.append("duplicate_alistairking")
        if r["reason"] == "duplicate_previous_external":
            flags.append("duplicate_previous_external")
        r["flags"] = "|".join(flags)
        if r["decision"] != "drop" and flags:
            r.update(decision="unreviewed", reason="needs_visual_review")
    write_rows(out / "scored.csv", rows)
    todo = [r for r in rows if r["flags"] and r["path"]]
    # Independent deterministic sample of unflagged candidates from each new source.
    rng = np.random.default_rng(1729)
    for source in sorted({r["source"] for r in rows}):
        eligible = [r for r in rows if not r["flags"] and r["path"] and r["source"] == source]
        if eligible:
            sample = rng.choice(
                len(eligible), size=max(1, int(np.ceil(0.1 * len(eligible)))), replace=False
            )
            for i in sample:
                eligible[i]["spotcheck"] = "1"
                todo.append(eligible[i])
    if review_all:
        todo = [r for r in rows if r["path"]]
    todo.sort(key=lambda r: (r["label"], int(r["id"])))
    write_rows(out / "scored.csv", rows)
    write_rows(out / "candidates.csv", todo)
    sheetdir = out / "review_sheets"
    sheetdir.mkdir(exist_ok=True)
    for s in range(0, len(todo), 24):
        clean.contact_sheet(
            out,
            todo[s : s + 24],
            sheetdir / f"sheet_{s // 24:03d}.jpg",
            lambda r: f"{r['pred'][:12]} {r['flags']}",
        )
    print(f"Scored: {len(todo)} flagged images on {(len(todo) + 23) // 24} sheets", flush=True)


def finalize(out, report, root):
    rows = clean.load_csv(out / "scored.csv")
    reviews = {r["id"]: r for r in clean.load_csv(out / "review.csv")}
    todo = clean.load_csv(out / "candidates.csv")
    assert all(r["id"] in reviews for r in todo), "Every flagged image must be reviewed"
    for r in rows:
        if r["readable"] == "1" and not r["brightness"]:
            meta, _ = clean.scan_one((int(r["id"]), root, root / r["input_path"]))
            for key in ("brightness", "sharpness", "contrast", "white_border", "pixel_sha256"):
                r[key] = meta[key]
        rv = reviews.get(r["id"])
        if rv and r["reason"] not in ("duplicate_alistairking", "duplicate_previous_external"):
            assert rv["decision"] in ("keep", "drop", "relabel")
            r.update(
                decision=rv["decision"], reason=rv["reason"], reviewer=rv.get("reviewer") or "codex_visual"
            )
            if rv["decision"] == "relabel":
                assert rv["new_label"] in clean.CLASS_TEXT
                r["final_label"] = rv["new_label"]
        elif rv:
            r["reviewer"] = rv.get("reviewer") or "codex_visual"
    groups = defaultdict(list)
    for r in rows:
        if r["decision"] in ("keep", "relabel"):
            groups[r["group_id"]].append(r)
    for members in groups.values():
        if len({r["final_label"] for r in members}) > 1:
            for r in members:
                r.update(decision="drop", reason="conflict_unresolved")
        else:
            members.sort(key=lambda r: (-float(r["sharpness"]), int(r["id"])))
            for r in members[1:]:
                r.update(decision="drop", reason="duplicate_external")
    for r in rows:
        r["split_policy"] = "train_only" if r["decision"] in ("keep", "relabel") else ""
    assert not any(r["decision"] == "unreviewed" for r in rows)
    write_rows(out / "external_manifest.csv", rows)
    kept = [r for r in rows if r["decision"] in ("keep", "relabel")]
    base = clean.load_csv(out / "alistairking_manifest_snapshot.csv")
    ak = [r for r in base if r["decision"] in ("keep", "relabel")]

    def stats(rr):
        values = [float(r["brightness"]) for r in rr]
        studio = sum(float(r.get("white_border", 0)) >= 0.6 for r in rr)
        return {
            "n": len(rr),
            "brightness_mean": float(np.mean(values)),
            "brightness_median": float(np.median(values)),
            "white_border_studio": studio,
            "studio_percent": 100 * studio / len(rr),
        }

    summary = {
        "inputs": len(rows),
        "kept": len(kept),
        "reviewed": len(reviews),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "drop_reasons": dict(Counter(r["reason"] for r in rows if r["decision"] == "drop")),
        "kept_per_class": dict(Counter(r["final_label"] for r in kept)),
        "external_kept": stats(kept),
        "alistairking_kept": stats(ak),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# External training-image audit",
        "",
        "All accepted additions have `split_policy=train_only`. Do not include them in validation or test.",
        "",
        f"Input: {len(rows)} provenance-tracked WasteNet v3 external images. Accepted: **{len(kept)}**. Dropped: **{len(rows) - len(kept)}**. Visual decisions recorded for **{len(reviews)}** flagged images.",
        "",
        f"Decoded {sum(r['readable'] == '1' for r in rows)} inputs; {sum(r['reason'] == 'tiny' for r in rows)} were excluded before embedding because their short side was below 96 pixels. Embedded {sum(bool(r['path']) for r in rows)} processed images. Review decisions: "
        + ", ".join(
            f"{v} {k}" for k, v in sorted(Counter(r["decision"] for r in reviews.values()).items())
        )
        + ". Quality metadata for size-excluded inputs describes the original image; their processed path and model scores are empty, and `input_path` identifies the original source file.",
        "",
        "## Per source",
        "",
        "| Source | Input | Accepted | Dropped | Drop reasons |",
        "|---|---:|---:|---:|---|",
    ]
    for source in sorted({r["source"] for r in rows}):
        rr = [r for r in rows if r["source"] == source]
        kk = sum(r["decision"] in ("keep", "relabel") for r in rr)
        reasons = Counter(r["reason"] for r in rr if r["decision"] == "drop")
        lines.append(
            f"| {source} | {len(rr)} | {kk} | {len(rr) - kk} | "
            + "; ".join(f"{k}: {v}" for k, v in reasons.items())
            + " |"
        )
    lines += [
        "",
        "## Per class",
        "",
        "Input/drop counts use original labels; additions use final reviewed labels.",
        "",
        "| Class | Input | Dropped | Relabel out | Relabel in | Train-only additions | Drop reasons |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for c in sorted(clean.CLASS_TEXT):
        rr = [r for r in rows if r["label"] == c]
        dd = [r for r in rr if r["decision"] == "drop"]
        ro = sum(r["label"] == c and r["final_label"] != c for r in kept)
        ri = sum(r["label"] != c and r["final_label"] == c for r in kept)
        reasons = "; ".join(f"{k}: {v}" for k, v in Counter(r["reason"] for r in dd).items())
        lines.append(
            f"| {c} | {len(rr)} | {len(dd)} | {ro} | {ri} | {sum(r['final_label'] == c for r in kept)} | {reasons} |"
        )
    matches = clean.load_csv(out / "alistairking_matches.csv")
    pairs = clean.load_csv(out / "duplicate_pairs.csv")
    lines += [
        "",
        "## Leakage and duplicate checks",
        "",
        f"Compared against all 15,000 raw alistairking images, including raw images excluded by cleaning. Confirmed {len(matches)} external/raw pairs involving {len({m['id'] for m in matches})} external images. {sum(r['reason'] == 'duplicate_alistairking' for r in rows)} rows excluded by the leak guard (including connected external duplicate group members).",
        "",
        f"Confirmed {len(pairs)} duplicate pairs within the eligible external set; {sum(r['reason'] == 'duplicate_external' for r in rows)} duplicate representatives excluded.",
        "",
        "Candidate cosine ≥0.93; verification is 64x64 gray normalized correlation ≥0.97, including horizontal flips. Both original field of view and delivered center crop are checked against raw images. External groups use exact pixel hashes plus the same cosine/correlation rule. IDs are namespaced `external_*`. `alistairking_matches.csv` records every confirmed pair; nearest fields record the highest-cosine raw neighbor, with separate matched fields for confirmed duplicates.",
        "",
        "## Brightness and scene shortcut",
        "",
        "| Set | Images | Mean gray brightness (0-255) | Median | White-border studio proxy |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, rr in (("Accepted external", kept), ("Cleaned alistairking snapshot", ak)):
        st = stats(rr)
        lines.append(
            f"| {title} | {st['n']} | {st['brightness_mean']:.1f} | {st['brightness_median']:.1f} | {st['white_border_studio']} ({st['studio_percent']:.1f}%) |"
        )
    lines += [
        "",
        "Brightness is measured on the delivered 256x256 crop using the cleaner's grayscale mean. The studio proxy uses the same white-border ≥0.6 rule for both sets; it misses colored studio backdrops and is not a semantic scene annotation. External sources and classes have different scene/brightness distributions, so source/background can remain a shortcut. Evaluate macro-F1 and the scene slice on one frozen, group-disjoint alistairking test set; compare training with and without these additions.",
        "",
        "## Reproduction and provenance",
        "",
        "`src/ingest_external.py` imports the cleaner's loader, metadata, flag rules, contact sheets and off-topic scoring; it does not modify the cleaner or its outputs. CLIP ViT-L/14 original and flipped embeddings are fp16, with separate GPU forwards of at most 16 images. Logistic regression (C=2, max_iter=2000) is fit on the saved cleaned-manifest snapshot using final labels. These external probabilities are inference scores, not out-of-fold estimates. Target-absent and illustration formulas use the cached cleaner text embeddings. All flagged deliverable images are visually reviewed, including hard-rule and duplicate flags; leak-guard exclusions cannot be overridden by review.",
        "",
        "Non-square inputs are resized preserving aspect ratio and center-cropped to 256x256; short side <96 is excluded. Provenance, source reference, author, licence note/URL, original SHA-256, scores and review reason are preserved per image. Dataset research-use notes are retained verbatim and do not imply redistribution permission. No optional new web images were collected.",
        "",
        "Outputs: `E:/wastewise-30/data/external/external_manifest.csv`, `review.csv`, `candidates.csv`, `review_sheets/`, `summary.json`, `scoring_rules.json`, and `alistairking_manifest_snapshot.csv`. Rerun stages with `--stage scan,embed,dedup,score` then `--stage finalize` after review. CLIP-based checks share model blind spots; the correlation guard does not prove absence of every crop/watermark variant.",
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def verify(out, root):
    rows = clean.load_csv(out / "external_manifest.csv")
    provenance = clean.load_csv(root / "external_provenance.csv")
    assert len(rows) == len(provenance)
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["input_path"] for r in rows} == {r["path"] for r in provenance}
    reviews = {r["id"] for r in clean.load_csv(out / "review.csv")}
    assert all(r["id"] in reviews for r in clean.load_csv(out / "candidates.csv"))
    assert all(r["id"] in reviews for r in rows if r["flags"] and r["path"])
    kept = [r for r in rows if r["decision"] in ("keep", "relabel")]
    assert len({r["group_id"] for r in kept}) == len(kept)
    for r in rows:
        assert r["decision"] in ("keep", "drop", "relabel")
        assert r["sha256"] and r["source_ref"] and r["license_note"]
        if r["readable"] == "1":
            assert r["brightness"] != "" and r["sharpness"] != ""
        if r["decision"] in ("keep", "relabel"):
            assert r["split_policy"] == "train_only"
            assert min(int(r["width"]), int(r["height"])) >= 96
            assert r["final_label"] in clean.CLASS_TEXT
            assert r["reason"] != "duplicate_alistairking"
            with Image.open(out / r["path"]) as im:
                assert im.size == (256, 256) and im.format == "PNG"
    for filename in ("clip_img.npy", "clip_img_flip.npy"):
        x = np.load(out / filename)
        assert x.shape == (len(rows), 768) and x.dtype == np.float16
        valid = [int(r["id"]) for r in rows if r["path"]]
        assert np.allclose(np.linalg.norm(x[valid].astype(np.float32), axis=1), 1, atol=0.002)
    match_ids = {r["id"] for r in clean.load_csv(out / "alistairking_matches.csv")}
    assert not match_ids.intersection(r["id"] for r in kept)
    print(
        f"Verified {len(rows)} manifest rows, {len(kept)} train-only PNGs, all reviews and embeddings",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("E:/wastewise-30/data/wastenet-v3"))
    p.add_argument("--base", type=Path, default=Path("E:/wastewise-30/data/clean"))
    p.add_argument("--out", type=Path, default=Path("E:/wastewise-30/data/external"))
    p.add_argument("--stage", default="scan,embed,dedup,score")
    p.add_argument("--against-external", type=Path, action="append")
    p.add_argument("--review-all", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--report", type=Path, default=Path("docs/external-data.md"))
    a = p.parse_args()
    assert 1 <= a.batch <= 16
    assert a.out.resolve() not in (a.root.resolve(), a.base.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    for stage in a.stage.split(","):
        print(f"[{stage}]", flush=True)
        if stage == "scan":
            scan(a.root, a.out)
        elif stage == "embed":
            embed(a.out, a.base, a.batch)
        elif stage == "dedup":
            dedup(a.out, a.base, a.against_external)
        elif stage == "score":
            score(a.out, a.base, a.review_all)
        elif stage == "finalize":
            finalize(a.out, a.report, a.root)
        elif stage == "verify":
            verify(a.out, a.root)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    main()
