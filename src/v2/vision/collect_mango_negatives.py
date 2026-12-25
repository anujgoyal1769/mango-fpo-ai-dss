"""Collect a reproducible COCO 2017 candidate subset for a mango-presence study.

Candidates are NOT approved training negatives until visually reviewed.
Run from the mango project root. No existing dataset is modified.
"""
import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import defaultdict, Counter
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image, ImageOps, ImageDraw

ROOT = Path("data/raw/mango_presence")
CANDIDATES = ROOT / "coco_candidates"
CACHE = ROOT / "source_cache"
REPORT = Path("reports/v2/vision/presence_candidates")
ANN_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
GROUPS = [
    ("other_fruit", ("apple", "banana", "orange"), (35, 9, 9)),
    ("vegetable", ("broccoli", "carrot"), (24, 6, 6)),
    ("objects", ("laptop", "cell phone", "book", "bottle", "cup", "keyboard"), (37, 9, 9)),
    ("other_scenes", ("person", "chair", "car", "bicycle", "dog", "potted plant"), (24, 6, 6)),
]
SPLITS = ("train", "validation", "test")
# COCO license IDs: CC BY, CC BY-SA, no known copyright restrictions, US government.
LICENSE_IDS = {4, 5, 7, 8}


def session():
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    sess = requests.Session()
    sess.mount("https://", HTTPAdapter(max_retries=retry))
    sess.headers["User-Agent"] = "Mango-FPO-academic-research/1.0"
    return sess


def download(sess, url, dest, limit):
    temp = dest.with_name(dest.name + ".part")
    try:
        with sess.get(url, stream=True, timeout=(15, 90)) as res:
            res.raise_for_status()
            size = 0
            with temp.open("wb") as f:
                for chunk in res.iter_content(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError("Download exceeded expected size limit")
                    f.write(chunk)
        if size == 0:
            raise ValueError("Empty download")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def choose(instances, captions):
    rng = random.Random(42)
    images = {i["id"]: i for i in instances["images"]}
    categories = {i["id"]: i["name"] for i in instances["categories"]}
    licenses = {i["id"]: i for i in instances["licenses"]}
    tags = defaultdict(set)
    for a in instances["annotations"]:
        if not a.get("iscrowd"):
            tags[a["image_id"]].add(categories[a["category_id"]])
    excluded = {a["image_id"] for a in captions["annotations"]
                if re.search(r"\bmango(?:es|s)?\b", a.get("caption", ""), re.I)}
    used = set()
    chosen = []
    for group, names, counts in GROUPS:
        pool = sorted(i for i, t in tags.items() if set(names) & t
                      and i in images and i not in excluded
                      and images[i]["license"] in LICENSE_IDS)
        rng.shuffle(pool)
        for split, n in zip(SPLITS, counts):
            available = [i for i in pool if i not in used]
            if len(available) < n:
                raise ValueError(f"Not enough eligible {group} candidates: {len(available)} < {n}")
            for i in available[:n]:
                im = images[i]
                file = im["file_name"]
                if not re.fullmatch(r"\d{12}\.jpg", file):
                    raise ValueError("Unexpected COCO filename")
                license = licenses[im["license"]]
                chosen.append(dict(image_id=i, split=split, group=group,
                    categories="; ".join(sorted(tags[i])), file_name=file,
                    path=str(CANDIDATES / split / file),
                    source_url=f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{file}",
                    original_source=im.get("flickr_url", ""), license=license["name"],
                    license_url=license["url"], review="UNREVIEWED", sha256="",
                    download_status="PENDING"))
                used.add(i)
    return chosen


def contact_sheets(rows):
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split and r["download_status"] == "OK"]
        for start in range(0, len(subset), 24):
            page = subset[start:start + 24]
            canvas = Image.new("RGB", (1200, 6 * 175), "#f4f4f4")
            draw = ImageDraw.Draw(canvas)
            for idx, row in enumerate(page):
                x, y = (idx % 4) * 300, (idx // 4) * 175
                with Image.open(row["path"]) as photo:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(photo).convert("RGB"), (285, 140))
                    canvas.paste(thumb, (x + (300 - thumb.width)//2, y))
                draw.text((x + 8, y + 143), f"COCO {row['image_id']} | {row['group']}", fill="black")
            canvas.save(REPORT / f"review_{split}_{start//24+1:02d}.jpg", quality=86)


def main():
    if not Path("app.py").is_file() or not Path("src/v2").is_dir():
        sys.exit("Run from your mango project root.")
    for d in [CACHE, REPORT, *(CANDIDATES / s for s in SPLITS)]:
        d.mkdir(parents=True, exist_ok=True)
    sess = session()
    archive = CACHE / "annotations_trainval2017.zip"
    if not archive.exists():
        print("Downloading official COCO annotations (~241 MB). Please wait.", flush=True)
        download(sess, ANN_URL, archive, 400 << 20)
    print("Reading candidate annotations...", flush=True)
    with zipfile.ZipFile(archive) as z:
        instances = json.loads(z.read("annotations/instances_val2017.json"))
        captions = json.loads(z.read("annotations/captions_val2017.json"))
    rows = choose(instances, captions)
    manifest = REPORT / "coco_candidates.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            old = {r["image_id"]: r for r in csv.DictReader(f)}
        if set(old) != {str(r["image_id"]) for r in rows}:
            sys.exit("Existing manifest differs from selection. Existing review preserved.")
        for r in rows:
            prev = old[str(r["image_id"])]
            if (prev["split"], prev["group"]) != (r["split"], r["group"]):
                sys.exit("Existing candidate split differs. Existing review preserved.")
            r["review"] = prev.get("review", "UNREVIEWED")
    seen = set()
    for ix, r in enumerate(rows, 1):
        dest = Path(r["path"])
        try:
            if not dest.exists():
                download(sess, r["source_url"], dest, 20 << 20)
            with Image.open(dest) as photo:
                photo.verify()
            r["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
            if r["sha256"] in seen:
                r["download_status"] = "DUPLICATE"
            else:
                r["download_status"] = "OK"
                seen.add(r["sha256"])
        except (requests.RequestException, OSError, ValueError) as exc:
            r["download_status"] = f"FAILED: {type(exc).__name__}"
        if ix % 10 == 0 or ix == len(rows):
            print(f"Checked {ix}/{len(rows)} images", flush=True)
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    contact_sheets(rows)
    counts = Counter((r["split"], r["download_status"]) for r in rows)
    print("Candidate download counts:", flush=True)
    for (split, status), count in sorted(counts.items()):
        print(f"{split}: {status} = {count}")
    print("Manifest:", manifest)
    print("Contact sheets:", REPORT)
    print("UNREVIEWED candidates only. No files moved into the actual negative training folders.")
    print("Review for actual absence of mango, near duplicates, and source license conditions before use.")


if __name__ == "__main__":
    main()
