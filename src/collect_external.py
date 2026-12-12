"""Rate-limited, per-file licensed collection for the Waste-30 balancing audit.

All data/cache/provenance files live under external/balance. Downloads are candidates,
not training data: run ingest_external and visual review before merging a v2 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from clean_waste30 import load_csv, save_csv
from PIL import Image

QUERIES = {
    "aluminum_food_cans": [
        "aluminium food can",
        "aluminum cat food can",
        "aluminium canned food",
        "tuna can",
        "cat food cans",
    ],
    "steel_food_cans": [
        "tin food cans",
        "tinplate canned food",
        "empty food cans",
        "canned beans tin",
        "steel food can",
    ],
    "office_paper": [
        "blank paper sheets",
        "printer paper ream",
        "stack office paper",
        "copy paper",
        "white paper sheets",
    ],
    "clothing": ["clothes pile", "shirt hanger", "folded garments", "clothes donation"],
    "plastic_soda_bottles": [
        "plastic Coca Cola bottle",
        "plastic Pepsi bottle",
        "PET Fanta bottle",
        "plastic soda bottles",
    ],
    "cardboard_boxes": ["cardboard boxes", "corrugated cardboard box", "empty shipping boxes"],
    "newspaper": [
        "folded newspapers",
        "newspaper on table",
        "stack newspapers",
        "discarded newspaper",
    ],
    "cardboard_packaging": [
        "cardboard packaging",
        "flattened cardboard",
        "torn cardboard",
        "cardboard packaging recycling",
    ],
    "plastic_trash_bags": ["garbage bags", "black rubbish bags", "trash bags waste"],
    "styrofoam_cups": [
        "styrofoam cup",
        "polystyrene cup",
        "foam coffee cup",
        "expanded polystyrene cups",
    ],
    "coffee_grounds": ["used coffee grounds", "spent coffee grounds", "coffee grounds filter"],
    "styrofoam_food_containers": [
        "polystyrene food container",
        "styrofoam takeaway box",
        "foam food tray",
        "foam clamshell container",
    ],
    "glass_cosmetic_containers": [
        "glass perfume bottles",
        "glass cosmetic jar",
        "empty perfume bottle",
    ],
    "plastic_shopping_bags": [
        "plastic shopping bag",
        "plastic carrier bag",
        "discarded plastic bag",
    ],
    "disposable_plastic_cutlery": ["plastic cutlery", "plastic disposable fork", "plastic spoons"],
    "eggshells": ["broken eggshells", "egg shells waste"],
    "food_waste": ["food scraps waste"],
    "glass_beverage_bottles": ["empty glass beverage bottles", "glass beer bottles"],
    "glass_food_jars": ["glass food jars", "empty jam jars"],
    "plastic_cup_lids": ["plastic cup lid", "disposable coffee cup lid", "plastic coffee lids"],
    "plastic_detergent_bottles": [
        "plastic detergent bottle",
        "dishwashing liquid bottle",
        "empty shampoo bottles",
    ],
    "plastic_food_containers": ["plastic food containers", "plastic takeaway container"],
    "plastic_straws": ["plastic drinking straws", "discarded plastic straw"],
    "tea_bags": ["used tea bags", "tea bag waste"],
}


class Client:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "WasteImageResearch/1.0 (noncommercial dataset audit)"
        self.last = 0.0
        self.cooldown_until = 0.0
        self.lock = threading.Lock()

    def get(self, url, **kwargs):
        for attempt in range(4):
            with self.lock:
                time.sleep(
                    max(0.0, self.last + 1.0 - time.monotonic(), self.cooldown_until - time.monotonic())
                )
                self.last = time.monotonic()
            try:
                r = self.session.get(url, timeout=60, **kwargs)
                if r.status_code in (429, 503):
                    delay = max(60, int(r.headers.get("Retry-After", "60")))
                    with self.lock:
                        self.cooldown_until = max(self.cooldown_until, time.monotonic() + delay)
                    time.sleep(delay)
                    continue
                r.raise_for_status()
                return r
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Rate limit: {url}")


def text(value):
    return html.unescape(re.sub("<[^>]+>", "", value or "")).strip()


def plan(out, base, previous):
    a = load_csv(base / "manifest.csv")
    live_external = previous / "external_manifest_v2.csv"
    b = load_csv(live_external if live_external.exists() else previous / "external_manifest.csv")
    ca = Counter(r["final_label"] for r in a if r["decision"] in ("keep", "relabel"))
    cb = Counter(r["final_label"] for r in b if r["decision"] in ("keep", "relabel"))
    rows = [
        {
            "label": c,
            "alistairking": ca[c],
            "external_before": cb[c],
            "total_before": ca[c] + cb[c],
            "max_new": max(0, min(400 - ca[c] - cb[c], ca[c] - cb[c])),
            "cap_binds": int(ca[c] < 175),
        }
        for c in sorted(ca)
    ]
    save_csv(out / "collection_plan.csv", rows)
    save_csv(out / "alistairking_before.csv", a)
    return {r["label"]: r["max_new"] for r in rows}


def commons(out, base, previous, labels=None):
    inputs = out / "inputs"
    cache = out / "api_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (inputs / "commons_balance").mkdir(parents=True, exist_ok=True)
    needs = plan(out, base, previous)
    client = Client()
    old = load_csv(previous / "external_manifest.csv")
    known_urls = {r["source_ref"] for r in old}
    provenance_path = inputs / "external_provenance.csv"
    rows = load_csv(provenance_path) if provenance_path.exists() else []
    seen = {r["source_ref"] for r in rows} | known_urls
    existing_counts = Counter(r["wastenet_label"] for r in rows if r["source"] == "commons_balance")
    rejected, errors = [], []
    for label, queries in QUERIES.items():
        if labels and label not in labels:
            continue
        need = needs.get(label, 0)
        if need <= 0:
            continue
        quota = max(35, min(350, need * 3))
        for query in queries:
            if existing_counts[label] >= quota:
                break
            params = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": 6,
                "gsrlimit": min(50, quota),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|size",
                "iiurlwidth": 640,
            }
            key = hashlib.sha256(query.encode()).hexdigest()[:16]
            cached = cache / f"{key}.json"
            try:
                if not cached.exists():
                    cached.write_text(
                        client.get("https://commons.wikimedia.org/w/api.php", params=params).text,
                        encoding="utf-8",
                    )
                data = json.loads(cached.read_text(encoding="utf-8"))
                pages = sorted(
                    data.get("query", {}).get("pages", {}).values(), key=lambda r: r.get("index", 0)
                )

                def fetch(page, label=label, query=query):
                    info = page.get("imageinfo", [{}])[0]
                    url = info.get("descriptionurl", "")
                    if not url or url in seen:
                        return None
                    meta = info.get("extmetadata", {})
                    license_name = text(meta.get("LicenseShortName", {}).get("value", ""))
                    license_url = text(meta.get("LicenseUrl", {}).get("value", ""))
                    valid = (
                        "creativecommons.org/licenses/by/" in license_url
                        or "creativecommons.org/licenses/by-sa/" in license_url
                        or "creativecommons.org/publicdomain/zero/" in license_url
                    )
                    if not valid or min(info.get("width", 0), info.get("height", 0)) < 192:
                        rejected.append(
                            {
                                "source_ref": url,
                                "reason": "license_or_size",
                                "license": license_name,
                            }
                        )
                        return None
                    title = page["title"].lower()
                    hints = {
                        "aluminum_food_cans": r"\b(cans?|tins?|canned|konserve|conserva)\b",
                        "steel_food_cans": r"\b(cans?|tins?|canned|konserve|conserva)\b",
                        "office_paper": r"paper|papier|ream|sheets?",
                    }
                    if label in hints and not re.search(hints[label], title):
                        rejected.append(
                            {
                                "source_ref": url,
                                "reason": "title_not_target",
                                "license": license_name,
                            }
                        )
                        return None
                    ident = str(page["pageid"])
                    dest = inputs / "commons_balance" / f"{ident}.jpg"
                    try:
                        if not dest.exists():
                            raw = client.get(info.get("thumburl", info["url"])).content
                            with Image.open(io.BytesIO(raw)) as im:
                                im.verify()
                            dest.write_bytes(raw)
                        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
                        return {
                            "path": dest.relative_to(inputs).as_posix(),
                            "source": "commons_balance",
                            "source_ref": url,
                            "source_parent": ident,
                            "source_label": page["title"],
                            "wastenet_label": label,
                            "license_note": license_name,
                            "license_url": license_url,
                            "author": text(meta.get("Artist", {}).get("value", ""))
                            or "Not supplied in Commons metadata",
                            "sha256": sha,
                            "description": text(meta.get("ImageDescription", {}).get("value", "")),
                            "collection_query": query,
                            "download_url": info.get("thumburl", info["url"]),
                        }
                    except (requests.RequestException, OSError, ValueError, RuntimeError) as e:
                        errors.append({"source_ref": url, "error": str(e)[:160]})
                        return None

                with ThreadPoolExecutor(max_workers=6) as executor:
                    for row in executor.map(fetch, pages):
                        if row:
                            rows.append(row)
                            seen.add(row["source_ref"])
                            existing_counts[label] += 1
                            save_csv(provenance_path, rows)
            except (requests.RequestException, ValueError, RuntimeError) as e:
                errors.append({"source_ref": query, "error": str(e)[:160]})
            print(
                f"{label}: {existing_counts[label]} candidates (need {need}); {query}", flush=True
            )
    if rejected:
        save_csv(out / "collection_rejected.csv", rejected)
    if errors:
        save_csv(out / "collection_errors.csv", errors)
    print(f"Collected {len(rows)} candidates", flush=True)


def realwaste(out):
    """Download the authors' archive; retain their conservative research-use licence."""
    cache = out / "source_cache"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "realwaste.zip"
    if not archive.exists():
        r = Client().get(
            "https://codeload.github.com/sam-single/realwaste/zip/refs/heads/main", stream=True
        )
        temp = archive.with_suffix(".partial")
        with temp.open("wb") as f:
            for block in r.iter_content(1024 * 1024):
                f.write(block)
        temp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        names = [
            n
            for n in z.namelist()
            if n.lower().endswith((".jpg", ".png", ".jpeg"))
            and any(
                f"/{c}/" in n for c in ("Cardboard", "Paper", "Metal", "Plastic", "Textile Trash")
            )
        ]
        for name in names:
            # Flatten category/name; no archive-provided path can escape the named directory.
            parts = Path(name).parts
            dest = cache / "realwaste" / parts[-2] / parts[-1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(name))
    (cache / "realwaste_license.json").write_text(
        json.dumps(
            {
                "source": "https://github.com/sam-single/realwaste",
                "license": "CC BY-NC-SA 4.0 (authors); UCI separately lists CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                "author": "Sam Single; Saeid Iranmanesh; Raad Raad",
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "extracted_candidates": len(names),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"RealWaste downloaded; {len(names)} material candidates extracted", flush=True)


def openimages(out):
    """Fetch boxed tin-can candidates with per-image CC attribution metadata."""
    cache = out / "source_cache" / "openimages"
    destroot = out / "openimages_inputs"
    cache.mkdir(parents=True, exist_ok=True)
    (destroot / "openimages_balance").mkdir(parents=True, exist_ok=True)
    client = Client()
    rows, errors = [], []
    for split in ("validation", "test"):
        urls = {
            "boxes": f"https://storage.googleapis.com/openimages/v5/{split}-annotations-bbox.csv",
            "metadata": f"https://storage.googleapis.com/openimages/2018_04/{split}/{split}-images-with-rotation.csv",
        }
        for key, url in urls.items():
            path = cache / f"{split}_{key}.csv"
            if not path.exists():
                path.write_bytes(client.get(url).content)
        boxes = {}
        for r in load_csv(cache / f"{split}_boxes.csv"):
            if r["LabelName"] != "/m/02jnhm" or r["IsDepiction"] != "0":
                continue
            area = (float(r["XMax"]) - float(r["XMin"])) * (float(r["YMax"]) - float(r["YMin"]))
            if area > boxes.get(r["ImageID"], {}).get("area", 0):
                boxes[r["ImageID"]] = {**r, "area": area}
        metadata = {
            r["ImageID"]: r
            for r in load_csv(cache / f"{split}_metadata.csv")
            if r["ImageID"] in boxes
        }

        def fetch(item, split=split, metadata=metadata):
            ident, box = item
            meta = metadata.get(ident, {})
            license_url = meta.get("License", "")
            if "creativecommons.org/licenses/by/2.0" not in license_url or not meta.get("Author"):
                return None
            target = destroot / "openimages_balance" / f"{split}_{ident}.jpg"
            try:
                url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{ident}.jpg"
                if not target.exists():
                    raw = client.get(url).content
                    with Image.open(io.BytesIO(raw)) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        bounds = (
                            int(float(box["XMin"]) * w),
                            int(float(box["YMin"]) * h),
                            int(float(box["XMax"]) * w),
                            int(float(box["YMax"]) * h),
                        )
                        crop = im.crop(bounds)
                        if min(crop.size) < 96:
                            return None
                        crop.save(target, quality=95)
                label = (
                    "aluminum_food_cans"
                    if re.search(r"alumin[ui]um", meta.get("Title", ""), re.I)
                    else "steel_food_cans"
                )
                return {
                    "path": target.relative_to(destroot).as_posix(),
                    "source": "openimages_balance",
                    "source_ref": meta.get("OriginalLandingURL")
                    or meta.get("OriginalURL")
                    or ident,
                    "source_parent": ident,
                    "source_label": f"Tin can; {meta.get('Title', '')}",
                    "wastenet_label": label,
                    "license_note": "CC BY 2.0 image; CC BY 4.0 box annotation",
                    "license_url": license_url,
                    "author": meta["Author"],
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "description": "Largest annotated tin-can box; visual review must reject beverage cans and non-food objects",
                    "collection_query": f"Open Images {split} /m/02jnhm",
                    "download_url": url,
                    "parent_metadata": json.dumps(meta),
                    "crop_box": json.dumps(box),
                }
            except (requests.RequestException, OSError, ValueError, RuntimeError) as e:
                errors.append({"source_ref": ident, "error": str(e)[:160]})
                return None

        with ThreadPoolExecutor(3) as executor:
            for r in executor.map(fetch, list(boxes.items())[:400]):
                if r:
                    rows.append(r)
                    fields = list(dict.fromkeys(k for rr in rows for k in rr))
                    save_csv(destroot / "external_provenance.csv", rows, fields)
        print(
            f"Open Images {split}: {len(boxes)} annotated images, {len(rows)} licensed crops saved total",
            flush=True,
        )
    if errors:
        save_csv(out / "openimages_errors.csv", errors)


def categories(out):
    """Use curated Commons categories to improve narrow-class precision over broad search."""
    categories = {
        "steel_food_cans": [
            "Canned food",
            "Canned beans",
            "Canned tomatoes",
            "Canned fish",
            "Canned food of Japan",
            "Canned food of the United States",
        ],
        "aluminum_food_cans": ["Canned cat food", "Cat food cans"],
        "office_paper": ["Copy paper", "Reams of paper", "Stacks of paper", "Paper sheets"],
        "coffee_grounds": ["Coffee grounds"],
        "styrofoam_cups": ["Expanded polystyrene cups", "Styrofoam cups of sweet tea"],
        "styrofoam_food_containers": ["Expanded polystyrene food containers", "Polystyrene trays"],
        "plastic_cup_lids": ["Disposable cup lids", "Plastic lids"],
        "plastic_straws": ["Plastic drinking straws"],
        "tea_bags": ["Tea bags", "Used tea bags"],
    }
    root = out / "category_inputs"
    (root / "commons_categories").mkdir(parents=True, exist_ok=True)
    cache = out / "api_cache"
    cache.mkdir(exist_ok=True)
    destprov = root / "external_provenance.csv"
    rows = load_csv(destprov) if destprov.exists() else []
    seen = {r["source_ref"] for r in rows}
    for oldroot in (out / "inputs", out.parent):
        oldfile = oldroot / (
            "external_provenance.csv" if oldroot == out / "inputs" else "external_manifest.csv"
        )
        if oldfile.exists():
            seen.update(r["source_ref"] for r in load_csv(oldfile))
    client = Client()
    for label, cats in categories.items():
        for cat in cats:
            params = {
                "action": "query",
                "format": "json",
                "generator": "categorymembers",
                "gcmtitle": f"Category:{cat}",
                "gcmtype": "file",
                "gcmlimit": 100,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|size",
                "iiurlwidth": 640,
            }
            key = hashlib.sha256(cat.encode()).hexdigest()[:16]
            pagecache = cache / f"category_{key}.json"
            if not pagecache.exists():
                pagecache.write_text(
                    client.get("https://commons.wikimedia.org/w/api.php", params=params).text,
                    encoding="utf-8",
                )
            data = json.loads(pagecache.read_text(encoding="utf-8"))
            pages = list(data.get("query", {}).get("pages", {}).values())

            def fetch(page, label=label, cat=cat):
                info = page.get("imageinfo", [{}])[0]
                url = info.get("descriptionurl", "")
                if not url or url in seen:
                    return None
                meta = info.get("extmetadata", {})
                license_url = text(meta.get("LicenseUrl", {}).get("value", ""))
                if not any(
                    x in license_url
                    for x in (
                        "creativecommons.org/licenses/by/",
                        "creativecommons.org/licenses/by-sa/",
                        "creativecommons.org/publicdomain/zero/",
                    )
                ):
                    return None
                if min(info.get("width", 0), info.get("height", 0)) < 192 or not info[
                    "url"
                ].lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    return None
                target = root / "commons_categories" / f"{page['pageid']}.jpg"
                try:
                    if not target.exists():
                        raw = client.get(info.get("thumburl", info["url"])).content
                        with Image.open(io.BytesIO(raw)) as im:
                            im.verify()
                        target.write_bytes(raw)
                    return {
                        "path": target.relative_to(root).as_posix(),
                        "source": "commons_categories",
                        "source_ref": url,
                        "source_parent": str(page["pageid"]),
                        "source_label": page["title"],
                        "wastenet_label": label,
                        "license_note": text(meta.get("LicenseShortName", {}).get("value", "")),
                        "license_url": license_url,
                        "author": text(meta.get("Artist", {}).get("value", ""))
                        or "Not supplied in Commons metadata",
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "description": text(meta.get("ImageDescription", {}).get("value", "")),
                        "collection_query": f"Category:{cat}",
                        "download_url": info.get("thumburl", info["url"]),
                    }
                except (requests.RequestException, OSError, ValueError, RuntimeError):
                    return None

            with ThreadPoolExecutor(4) as executor:
                for r in executor.map(fetch, pages):
                    if r:
                        rows.append(r)
                        seen.add(r["source_ref"])
                        save_csv(destprov, rows)
            print(f"Category {cat}: {len(rows)} collected total", flush=True)


def openlabels(out):
    """Additional exact image-level classes from OI's small validation/test subsets."""
    cache = out / "source_cache" / "openimages"
    root = out / "openlabels_inputs"
    (root / "openimages_labels").mkdir(parents=True, exist_ok=True)
    client = Client()
    mapping = {
        "/m/05jnl": ("newspaper", 130),
        "/m/05lw7z": ("plastic_trash_bags", 120),
        "/m/0f52bd": ("eggshells", 45),
        "/m/01fgyj": ("tea_bags", 80),
        "/m/03v5tg": ("plastic_straws", 100),
        "/m/02tlcn": ("plastic_straws", 100),
        "/m/0p833": ("glass_cosmetic_containers", 100),
        "/m/016jr1": ("styrofoam_food_containers", 120),
        "/m/01rw56": ("coffee_grounds", 100),
        "/m/0641k": ("office_paper", 160),
        "/m/02p5f1q": ("styrofoam_cups", 160),
        "/m/05gqfk": ("plastic_shopping_bags", 90),
    }
    destprov = root / "external_provenance.csv"
    rows = load_csv(destprov) if destprov.exists() else []
    seen = {r["source_parent"] for r in rows}
    old = out / "openimages_inputs" / "external_provenance.csv"
    if old.exists():
        seen.update(r["source_parent"] for r in load_csv(old))
    counts = Counter(r["wastenet_label"] for r in rows)
    for split in ("validation", "test"):
        path = cache / f"{split}_labels.csv"
        if not path.exists():
            name = "val" if split == "validation" else "test"
            path.write_bytes(
                client.get(
                    f"https://storage.googleapis.com/openimages/v7/oidv7-{name}-annotations-human-imagelabels.csv"
                ).content
            )
        labels = {}
        # Stream rather than materializing all human labels in low host RAM.
        import csv

        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["LabelName"] in mapping and float(r["Confidence"]) == 1:
                    labels.setdefault(r["LabelName"], set()).add(r["ImageID"])
        metadata = {r["ImageID"]: r for r in load_csv(cache / f"{split}_metadata.csv")}
        for mid, (label, cap) in mapping.items():
            items = [
                (ident, metadata[ident])
                for ident in sorted(labels.get(mid, []))
                if ident not in seen and ident in metadata
            ]

            def fetch(item, split=split, label=label, mid=mid):
                ident, meta = item
                license_url = meta.get("License", "")
                if "creativecommons.org/licenses/by/2.0" not in license_url or not meta.get(
                    "Author"
                ):
                    return None
                target = root / "openimages_labels" / f"{split}_{ident}.jpg"
                url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{ident}.jpg"
                try:
                    if not target.exists():
                        raw = client.get(url).content
                        with Image.open(io.BytesIO(raw)) as im:
                            if min(im.size) < 192:
                                return None
                            im.verify()
                        target.write_bytes(raw)
                    return {
                        "path": target.relative_to(root).as_posix(),
                        "source": "openimages_labels",
                        "source_ref": meta.get("OriginalLandingURL")
                        or meta.get("OriginalURL")
                        or ident,
                        "source_parent": ident,
                        "source_label": meta.get("Title", ""),
                        "wastenet_label": label,
                        "license_note": "CC BY 2.0 image; CC BY 4.0 image-level annotation",
                        "license_url": license_url,
                        "author": meta["Author"],
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "description": f"Positive human-verified Open Images label {mid}; provisional Waste-30 mapping; visual review required",
                        "collection_query": f"OI {split} human label {mid}",
                        "download_url": url,
                        "parent_metadata": json.dumps(meta),
                    }
                except (requests.RequestException, OSError, ValueError, RuntimeError):
                    return None

            with ThreadPoolExecutor(3) as executor:
                for r in executor.map(fetch, items[: max(0, cap - counts[label])]):
                    if r:
                        rows.append(r)
                        counts[label] += 1
                        seen.add(r["source_parent"])
                        save_csv(destprov, rows)
            print(
                f"OI {split} {label}: {len(items)} available; {counts[label]} collected total",
                flush=True,
            )


def clothing(out, sample_size=480):
    """Import a stratified real-photo sample from the verified author CC0 mirror.

    Uses one image per original UUID; never imports full-size and resized variants
    of the same photograph. All selected images still need normal pipeline review.
    """
    import shutil

    source = out.parent / "sources" / "clothing-dataset-full"
    metadata = json.loads((source / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata["info"]["ownerUser"] == "agrigorev"
    assert any(license_info["name"] == "CC0-1.0" for license_info in metadata["info"]["licenses"])
    allowed = {
        "T-Shirt",
        "Longsleeve",
        "Pants",
        "Shirt",
        "Dress",
        "Outwear",
        "Shorts",
        "Hat",
        "Skirt",
        "Polo",
        "Undershirt",
        "Blazer",
        "Hoodie",
        "Body",
        "Top",
        "Blouse",
    }
    labels = load_csv(source / "images.csv")
    groups = {}
    for r in labels:
        path = source / "author_images" / f"{r['image']}.jpg"
        if r["label"] not in allowed or not path.exists():
            continue
        with Image.open(path) as im:
            if min(im.size) < 192:
                continue
        groups.setdefault(r["label"], []).append(r)
    # Round robin keeps garment types represented instead of taking only T-shirts.
    for c in groups:
        groups[c].sort(key=lambda r: hashlib.sha256(("1729" + r["image"]).encode()).hexdigest())
    selected = []
    while len(selected) < sample_size and any(groups.values()):
        for c in sorted(groups):
            if groups[c] and len(selected) < sample_size:
                selected.append(groups[c].pop())
    root = out / "clothing_inputs"
    destroot = root / "clothing_cc0"
    destroot.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in selected:
        path = source / "author_images" / f"{r['image']}.jpg"
        dest = destroot / path.name
        shutil.copyfile(path, dest)
        rows.append(
            {
                "path": dest.relative_to(root).as_posix(),
                "source": "clothing_cc0",
                "source_ref": f"https://github.com/alexeygrigorev/clothing-dataset/blob/master/images/{path.name}",
                "source_parent": r["image"],
                "source_label": r["label"],
                "wastenet_label": "clothing",
                "license_note": "CC0-1.0; author release and Kaggle dataset metadata verified",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "author": f"Dataset contributor sender_id={r['sender_id']}; curator Alexey Grigorev",
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "description": f"Original garment category {r['label']}; contributor {r['sender_id']}; only one released photo per UUID, no synthetic/augmented copies",
                "collection_query": "Kaggle agrigorev/clothing-dataset-full; official author image mirror",
                "download_url": f"https://raw.githubusercontent.com/alexeygrigorev/clothing-dataset/master/images/{path.name}",
            }
        )
    save_csv(root / "external_provenance.csv", rows)
    print(
        f"Imported {len(rows)} CC0 clothing candidates: {dict(Counter(r['source_label'] for r in rows))}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("E:/wastewise-30/data/external/balance"))
    p.add_argument("--base", type=Path, default=Path("E:/wastewise-30/data/clean"))
    p.add_argument("--previous", type=Path, default=Path("E:/wastewise-30/data/external"))
    p.add_argument(
        "--labels", help="Optional comma-separated target classes for a resumed collection"
    )
    p.add_argument(
        "--stage",
        choices=("commons", "realwaste", "openimages", "categories", "openlabels", "clothing"),
        default="commons",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "commons":
        commons(a.out, a.base, a.previous, set(a.labels.split(",")) if a.labels else None)
    elif a.stage == "realwaste":
        realwaste(a.out)
    elif a.stage == "openimages":
        openimages(a.out)
    elif a.stage == "categories":
        categories(a.out)
    elif a.stage == "openlabels":
        openlabels(a.out)
    else:
        clothing(a.out)


if __name__ == "__main__":
    main()
