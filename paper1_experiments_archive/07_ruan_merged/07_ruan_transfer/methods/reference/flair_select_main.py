"""Select balanced official-split FLAIR-HUB observations without inspecting scores."""
import csv
import json
import random
from collections import Counter,defaultdict,deque
from datetime import date
from pathlib import Path
import sys

QUOTA={"train":7500,"valid":1000,"test":1500}

def limit(rows,n,seed):
    rng=random.Random(seed)
    sites=defaultdict(list)
    for r in rows:
        sites[r["roi"]].append(r)
    keys=sorted(sites)
    rng.shuffle(keys)
    for r in sites.values():
        rng.shuffle(r)
    queue=deque(keys)
    selected=[]
    while queue and len(selected)<n:
        key=queue.popleft()
        selected.append(sites[key].pop())
        if sites[key]:
            queue.append(key)
    return selected

def select(paths, exclusions):
    rows=[]
    used=set()
    for path in paths:
        with path.open(newline="",encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                key=row["roi"],row["date"]
                if key in used:
                    raise ValueError(f"Duplicate ROI and date: {key}")
                used.add(key)
                if row["roi"] in exclusions or int(row["forest_px"])<25:
                    continue
                if row["view"]=="cloud" and int(row["cloud_forest_px"])<15:
                    continue
                rows.append(row)
    out=[]
    for i,(split,quota) in enumerate(QUOTA.items()):
        eligible=[r for r in rows if r["partition"]==split]
        cloudy=[r for r in eligible if r["view"]=="cloud"]
        clear=[r for r in eligible if r["view"]=="clear"]
        c=limit(cloudy,quota//2,13+i)
        a=limit(clear,quota-len(c),23+i)
        if len(a)+len(c)<quota:
            seen={(r["roi"],r["date"]) for r in a+c}
            c+=limit([r for r in cloudy if (r["roi"],r["date"]) not in seen],quota-len(a)-len(c),33+i)
        out.extend(a+c)
        print(split,"selected",len(a)+len(c),"clear",len(a),"cloudy",len(c),"ROIs",len({r["roi"] for r in a+c}),flush=True)
    return out

def main():
    excluded=Path(__file__).with_name("FLAIR-HUB_官方划分空间重叠核查.csv")
    with excluded.open(newline="",encoding="utf-8-sig") as file:
        exclusions={r["exclude_lower_priority_roi"] for r in csv.DictReader(file)}
    paths=sorted({f for root in sys.argv[1:] for f in Path(root).glob("*_observations.csv")})
    if not paths: raise SystemExit("No screened domain manifests")
    results=select(paths,exclusions)
    keyed=defaultdict(lambda:defaultdict(list))
    for r in results:
        keyed[r["roi"]][r["view"]].append(r["date"])
    n=Counter(r["partition"] for r in results)
    pairs=[]
    def parse(v):
        return date.fromisoformat(v[:4]+"-"+v[4:6]+"-"+v[6:])
    for r in results:
        if r["view"]!="cloud": continue
        target=parse(r["date"])
        options=[(abs((parse(ref)-target).days),ref) for ref in keyed[r["roi"]]["clear"]]
        near=[x for x in options if 0<x[0]<=30]
        if near:
            d,ref=min(near)
            pairs.append({"roi":r["roi"],"partition":r["partition"],"cloud":r["date"],"clear":ref,"days":d})
    print("within-30-day pairs",dict(Counter(r["partition"] for r in pairs)))
    ready=all(n[k]>=v for k,v in QUOTA.items())
    output=Path("flair_main_frozen_candidates.json" if ready else "flair_candidate_snapshot.json")
    output.write_text(json.dumps({"quota_met":ready,"quota":QUOTA,"counts":dict(n),"records":results,"pairs":pairs},indent=2))
    print(output,flush=True)

if __name__=="__main__":
    main()
