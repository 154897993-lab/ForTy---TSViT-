"""Metadata screening only. No test files, no image inference."""
import csv, hashlib, datetime as dt
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
base = Path(__file__).resolve().parent
groups = {}
def date(r):
    return dt.date.fromisoformat(r["s2_date"][:10])
with (base/"pair_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["split","roi","land_cover","target","reference","days","target_bin","same_grid"])
    for s in ("train","val"):
        path = base/(s+"_meta.csv")
        if not path.exists():
            data = urlopen("https://huggingface.co/datasets/csaybar/CloudSEN12-high/resolve/main/"+s+"/metadata.csv",timeout=45).read()
            path.write_bytes(data)
        print(s, hashlib.sha256(path.read_bytes()).hexdigest())
        g = groups[s] = defaultdict(list)
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            g[r["roi_id"]].append(r)
        pairs = []
        for roi,rows in g.items():
            refs = [r for r in rows if r["cloud_coverage"]=="cloud-free"]
            for t in rows:
                if t in refs or not refs: continue
                a = min(refs,key=lambda r:(abs(date(r)-date(t)),r["s2_id"]))
                days = abs((date(t)-date(a)).days)
                same = all(t[k]==a[k] for k in ("proj_epsg","proj_transform","proj_shape"))
                w.writerow([s,roi,t["land_cover"],t["s2_id"],a["s2_id"],days,t["cloud_coverage"],same])
                pairs.append((roi,t["land_cover"],days,same,date(t).year,date(a).year))
        for lc in (None,"10"):
            p = [x for x in pairs if not lc or x[1]==lc]
            print(s,lc,"roi",len({k for k,v in g.items() if not lc or v[0]["land_cover"]==lc}),"grid mismatch",sum(not x[3] for x in p))
            for d in (15,30,60,99999):
                q = [x for x in p if 0<x[2]<=d and x[3]]
                print(d,len(q),len(set(x[0] for x in q)), "both2020 roi",len({x[0] for x in q if x[4]==x[5]==2020}))
print("ROI overlap",len(set(groups["train"]) & set(groups["val"])))
