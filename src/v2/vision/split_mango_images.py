"""Create grouped split manifests from the Rajshahi audit, preserving every original.
Source: Saha et al., Mendeley Data, DOI 10.17632/zm96zbb9fm.1, CC BY 4.0.
Run from project root with audit_mango_images.py alongside this file.
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from audit_mango_images import inspect, EXPECTED, ROOT

def check(ok, msg):
    if not ok:
        raise SystemExit(msg)

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, header, rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def allocate(groups,labels):
    names=("train","validation","test")
    counts={s:Counter() for s in names}
    totals=Counter(labels.values())
    targets={s:{c:n*r for c,n in totals.items()} for s,r in zip(names,(.7,.15,.15))}
    rng=random.Random(42)
    ordered=sorted(groups)
    rng.shuffle(ordered)
    ordered.sort(key=lambda g:-len(groups[g]))
    assignments={}
    for g in ordered:
        freq=Counter(labels[h] for h in groups[g])
        def change(s):
            return sum((2*(counts[s][c]-targets[s][c])*n+n*n)/totals[c]
                       for c,n in freq.items())
        s=min(names,key=change)
        counts[s].update(freq)
        assignments[g]=s
    check(all(counts[s][c] for c in totals for s in names),"Missing class. Review image groups.")
    return counts,assignments

def main():
    audit=Path(sys.argv[1]) if len(sys.argv)>1 else max(Path("reports/v2/vision").glob("audit_*"),default=None)
    check(audit and all((audit/f).is_file() for f in ["summary.txt","inventory.csv","review.csv"]),
          "Complete audit missing. Run audit_mango_images.py first.")
    rows=read(audit/"inventory.csv")
    check(Counter(r["label"] for r in rows)==EXPECTED,"Unexpected class counts. Check audit.")
    paths={}; labels={}; photos={}; excluded=[]
    print("Checking audited images...",flush=True)
    for r in sorted(rows,key=lambda x:x["path"]):
        p=Path(r["path"])
        check(p.is_file() and p.is_relative_to(ROOT) and not r["error"] and p.parent.name==r["label"],
              f"Check file and repeat audit: {p}")
        size,h,_=inspect(p)
        check(h==r["pixel_sha256"] and size==(500,500) and str(p) not in paths,"Audit mismatch. Repeat audit.")
        paths[str(p)]=h
        if h in photos:
            check(labels[h]==r["label"],"Conflicting duplicate labels. Review before splitting.")
            excluded.append((p,photos[h]))
        else:
            photos[h]=p
            labels[h]=r["label"]
    parent={h:h for h in photos}
    def find(h):
        while parent[h]!=h:
            parent[h]=parent[parent[h]]
            h=parent[h]
        return h
    pairs=[]
    for r in read(audit/"review.csv"):
        a,b=paths[r["image_a"]],paths[r["image_b"]]
        if r["kind"]=="exact_pixels" and a==b:
            continue
        check(r["kind"]=="visual_candidate" and a!=b,"Unexpected review entry.")
        x,y=sorted((find(a),find(b)))
        parent[y]=x
        pairs.append((a,b,r["dhash_distance"]))
    check(f"Similar pairs to review: {len(pairs)}" in (audit/"summary.txt").read_text().splitlines(),
          "Review file incomplete. Repeat audit.")
    groups=defaultdict(list)
    for h in photos:
        groups[find(h)].append(h)
    counts,assignment=allocate(groups,labels)
    split={h:assignment[find(h)] for h in photos}
    check(all(split[a]==split[b] for a,b,_ in pairs),"Split overlap detected.")
    out=Path("reports/v2/vision")/datetime.now().strftime("split_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write(out/"splits.csv",["path","label","split","group","pixel_sha256"],
          ((photos[h],labels[h],split[h],find(h),h) for h in sorted(photos)))
    write(out/"excluded.csv",["extra_copy","kept"],excluded)
    pairs.sort(key=lambda x:labels[x[0]]==labels[x[1]])
    write(out/"pairs.csv",["id","image_a","image_b","distance","split"],
          ((i,photos[a],photos[b],d,split[a]) for i,(a,b,d) in enumerate(pairs,1)))
    for start in range(0,len(pairs),8):
        sheet=Image.new("RGB",(740,840),"white")
        draw=ImageDraw.Draw(sheet)
        for j,(a,b,d) in enumerate(pairs[start:start+8]):
            x,y=(j%2)*370,(j//2)*210
            draw.text((x+6,y+2),f"#{start+j+1}   {labels[a]} / {labels[b]}   d={d}",fill="black")
            for k,h in enumerate((a,b)):
                with Image.open(photos[h]) as im:
                    sheet.paste(ImageOps.exif_transpose(im).convert("RGB").resize((178,178)),(x+6+k*181,y+22))
        sheet.save(out/f"review_{start//8+1:02}.jpg",quality=90)
    lines=[f"Audit: {audit}",f"Unique: {len(photos)} | Extra copies skipped: {len(excluded)}",
           f"Grouped pairs: {len(pairs)} | Cross-split flagged pairs: 0",
           f"Pairs with different labels: {sum(labels[a]!=labels[b] for a,b,_ in pairs)}",
           "Class             train  validation  test"]
    for c in sorted(EXPECTED):
        lines.append(f"{c:16}"+''.join(f"{n[c]:8}" for n in counts.values()))
    lines.append("Total           "+''.join(f"{sum(n.values()):8}" for n in counts.values()))
    lines.append(f"Saved: {out}")
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__=="__main__":
    main()
