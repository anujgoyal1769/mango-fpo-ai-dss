"""Read-only audit of Rajshahi mango images. Run from the project root.
Source: Saha et al., Mendeley Data, doi:10.17632/zm96zbb9fm.1 (CC BY 4.0).
"""
import csv
import hashlib
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path("data/raw/mango_images")
EXPECTED = {"Fully Ripe":450, "Over Ripe":303, "Rotten":85, "Semi Ripe":625, "Unripe":986}

def inspect(path):
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    tiny = rgb.convert("L").resize((9,8), Image.Resampling.LANCZOS)
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(tiny.getpixel((x,y)) > tiny.getpixel((x+1,y)))
    return rgb.size, digest, bits

def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and
                   p.suffix.lower() in {".jpg",".jpeg",".webp",".png"} and
                   not any(s.startswith(".") or s=="__MACOSX" for s in p.parts))
    if not files:
        raise SystemExit("No images found. Run from the project root after extraction.")
    out = Path("reports/v2/vision") / datetime.now().strftime("audit_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    groups = defaultdict(list)
    fingerprints = {}
    labels = Counter(p.parent.name for p in files)
    bad = sizes = 0
    with (out/"inventory.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path","label","width","height","pixel_sha256","error"])
        for i,p in enumerate(files,1):
            if i%500==0:
                print("Checking",i,"of",len(files),flush=True)
            try:
                (a,b),key,bits = inspect(p)
            except Exception as e:
                bad += 1
                w.writerow([p,p.parent.name,"","","",type(e).__name__])
                continue
            sizes += (a,b)!=(500,500)
            groups[key].append(p)
            fingerprints[key] = bits
            w.writerow([p,p.parent.name,a,b,key,""])
    conflicts = duplicates = near = 0
    with (out/"review.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind","image_a","image_b","dhash_distance"])
        for paths in groups.values():
            conflict = len({p.parent.name for p in paths})>1
            conflicts += conflict
            duplicates += len(paths)-1
            for p in paths[1:]:
                w.writerow(["label_conflict_group" if conflict else "exact_pixels",paths[0],p,0])
        # Heuristic only. Review pairs visually before splitting or excluding any photos.
        for a,b in combinations(groups,2):
            d = (fingerprints[a]^fingerprints[b]).bit_count()
            if d<=4:
                near += 1
                w.writerow(["visual_candidate",groups[a][0],groups[b][0],d])
    summary = [
        f"Images scanned: {len(files)}", f"Class counts match: {labels==EXPECTED}",
        f"Unreadable: {bad}", f"Readable outside 500x500: {sizes}",
        f"Unique decoded RGB images: {len(groups)}",
        f"Extra exact copies: {duplicates}", f"Conflicting exact groups: {conflicts}",
        f"Similar pairs to review: {near}", f"Reports: {out}"]
    print("\n".join(summary))
    (out/"summary.txt").write_text("\n".join(summary)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
