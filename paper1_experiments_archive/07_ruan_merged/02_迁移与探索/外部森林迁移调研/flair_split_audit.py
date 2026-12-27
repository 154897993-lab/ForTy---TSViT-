"""Audit positive-area geographic overlap across the official FLAIR-HUB split_1."""
from collections import Counter
from pathlib import Path
from itertools import combinations
import csv
import sqlite3
from math import isfinite

base=Path(__file__).resolve().parent
with sqlite3.connect(base/"flair_metadata/GLOBAL_ALL_MTD_GEOM.gpkg") as db:
    db.execute("ATTACH DATABASE ? AS split",(str(base/"flair_metadata/GLOBAL_ALL_MTD_SPLIT.gpkg"),))
    records=db.execute("""SELECT DISTINCT g.ROI_id, g.ROI_xmin, g.ROI_xmax, g.ROI_ymin, g.ROI_ymax, s.split_1
                         FROM GLOBAL_ALL_MTD_GEOM g JOIN split.GLOBAL_ALL_MTD_SPLIT s USING(patch_id)""").fetchall()
rows=[]
for roi,x0,x1,y0,y1,split in records:
    b=tuple(map(float,(x0,x1,y0,y1)))
    assert all(map(isfinite,b)) and b[0]<b[1] and b[2]<b[3]
    rows.append((roi,*b,split))
assert len({r[0] for r in rows})==len(rows)
priority={"train":0,"valid":1,"test":2}
with (base/"FLAIR-HUB_官方划分空间重叠核查.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["roi_a","split_a","roi_b","split_b","overlap_m2","exclude_lower_priority_roi"])
    exclusions=set()
    n=0
    for a,b in combinations(sorted(rows),2):
        ra,x0,x1,y0,y1,sa=a
        rb,i0,i1,j0,j1,sb=b
        if sa==sb: continue
        dx=min(x1,i1)-max(x0,i0)
        dy=min(y1,j1)-max(y0,j0)
        if min(dx,dy)<=.001: continue
        drop=ra if priority[sa]<priority[sb] else rb
        exclusions.add(drop);n+=1
        w.writerow([ra,sa,rb,sb,round(dx*dy,3),drop])
print("Official split_1",dict(Counter(r[-1] for r in rows)))
print("Cross-split overlap pairs",n,"excluded lower-priority ROIs",len(exclusions))
print("Disjoint remaining",dict(Counter(r[-1] for r in rows if r[0] not in exclusions)))
