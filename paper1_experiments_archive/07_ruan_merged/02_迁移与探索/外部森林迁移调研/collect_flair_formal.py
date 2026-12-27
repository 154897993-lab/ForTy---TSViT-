"""Collect the formal FLAIR-HUB run, verify receipts, and regenerate metrics."""
import csv
import hashlib
import io
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean,stdev
import sys
import tarfile
import time
from urllib.request import urlopen
import zipfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts
SHA="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
METHODS=(("A","DualSup","ACloudAug"),("CACstar","CACNoKL"))

def fetch(i):
    side=i+1
    files={}
    for method in METHODS[i]:
        cmd=f"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
grep -qx ALL_FORMAL_RUNS_S3_VERIFIED_GPU{side} formal.log
archive=flair-review-{method}.tar.gz
tar czf "$archive" formal_runs/{method}/seed*/*.csv formal_runs/{method}/seed*/*receipt.txt
url=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/formal-v1/{SHA}/review/$archive
aws s3 cp "$archive" "$url" --only-show-errors --checksum-algorithm SHA256
sha256sum "$archive" | cut -d ' ' -f 1
aws s3 presign "$url" --expires-in 600
"""
        for _ in range(4):
            try:
                expected,url=hosts.ssh(i,cmd).decode().splitlines()
                with urlopen(url,timeout=25) as response:
                    blob=response.read()
                assert hashlib.sha256(blob).hexdigest()==expected
                break
            except Exception as e:
                print(side,method,type(e).__name__,flush=True)
                time.sleep(2)
        else:
            raise RuntimeError(f"Cannot collect GPU {side} {method}")
        with tarfile.open(fileobj=io.BytesIO(blob)) as a:
            files.update({entry.name:a.extractfile(entry).read() for entry in a.getmembers() if entry.isfile()})
    assert len(files)==21*len(METHODS[i]),(i,len(files))
    for method in METHODS[i]:
        for seed in (13,14,15):
            path=f"formal_runs/{method}/seed{seed}/"
            for split in ("valid","test"):
                entries={r.rsplit("/",1)[-1]:r.split()[0] for r in files[path+split+"_receipt.txt"].decode().splitlines()}
                for stage in ("before","after"):
                    filename=f"{split}_{stage}.csv"
                    assert hashlib.sha256(files[path+filename]).hexdigest()==entries[filename]
            assert all(SHA in line for line in files[path+"weights_receipt.txt"].decode().splitlines())
    print("OUTPUTS_VERIFIED",side,len(files),flush=True)
    return files

def encode(rows):
    b=io.StringIO()
    csv.writer(b).writerows(rows)
    return b.getvalue().encode("utf-8-sig")

def metric(conf):
    tn,fp,fn,tp=conf
    a=tp/(tp+fp+fn) if tp+fp+fn else None
    b=tn/(tn+fp+fn) if tn+fp+fn else None
    return a,(a+b)/2 if a is not None and b is not None else None

def scores(files,manifest):
    full=[]
    per_seed=[]
    inv={(r["partition"],r["roi"],r["date"]):(r["view"],float(r["cloud_fraction"])) for r in manifest["records"]}
    for name,body in files.items():
        if not name.endswith(".csv"): continue
        totals=defaultdict(lambda:[0,0,0,0])
        support=defaultdict(set)
        pairs=defaultdict(set)
        seen=set()
        rows=csv.DictReader(io.StringIO(body.decode()))
        for r in rows:
            method,seed,stage,split,roi,date,scene,coverage,region=[r[k] for k in
                ("method","seed","stage","split","roi","date","scene","cover","region")]
            expected=inv[(split,roi,date)]
            assert scene==expected[0] and float(coverage)==expected[1]
            conf=[int(r[k]) for k in ("tn","fp","fn","tp")]
            if region=="full":
                assert (roi,date) not in seen
                seen.add((roi,date))
            if region in ("paired_cloud","paired_clear") and sum(conf)>0:
                pairs[region].add((roi,date))
            label="all"
            if scene=="cloud":
                low=max(v for v in (0,5,20,40,60,80) if float(coverage)*100>=v)
                label=f"{low}%+"
            for a,b in (("all","all"),(scene,"all"),(scene,label)) if label!="all" else (("all","all"),(scene,"all")):
                key=(a,b,region)
                if sum(conf)>0: support[key].add(roi)
                for j,n in enumerate(conf): totals[key][j]+=n
        assert len(seen)==manifest["counts"][split]
        assert pairs["paired_cloud"]==pairs["paired_clear"]
        for key,c in sorted(totals.items()):
            tree,miou=metric(c)
            full.append([method,seed,stage,split,*key,len(support[key]),*c,tree,miou])
            if key[1]=="all" and tree is not None and miou is not None:
                per_seed.append((method,seed,split,stage,key[0],key[2],len(support[key]),tree,miou))
    return full,per_seed

def main():
    with ThreadPoolExecutor(2) as pool:
        all_files={}
        for data in pool.map(fetch,(0,1)): all_files.update(data)
    manifest_path=HERE/"flair_main_frozen_candidates.json"
    raw=manifest_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    manifest=json.loads(raw)
    results,each=scores(all_files,manifest)
    detail=encode([["method","seed","stage","split","scene","cloud_bin_lower","region","roi_count","tn","fp","fn","tp","forest_iou","miou"],*results])
    idx={(m,s,sp,phase,scene,reg):(n,t,mi) for m,s,sp,phase,scene,reg,n,t,mi in each}
    headline=[["method","split","scene","region","metric","before_mean_pct","after_mean_pct","delta_pp","delta_sd_pp"]]
    keys=[("clear","full"),("cloud","full"),("cloud","cloud_pixels"),("all","full"),("all","paired_cloud"),("all","paired_clear")]
    for m in sum(METHODS,()):
        for sp in ("valid","test"):
            for scene,region in keys:
                for metric_name,col in (("forest_iou",1),("miou",2)):
                    before=[idx[(m,str(seed),sp,"before",scene,region)][col]*100 for seed in (13,14,15)]
                    after=[idx[(m,str(seed),sp,"after",scene,region)][col]*100 for seed in (13,14,15)]
                    delta=[y-x for x,y in zip(before,after)]
                    headline.append([m,sp,scene,region,metric_name,*[round(v,4) for v in (mean(before),mean(after),mean(delta),stdev(delta))]])
                    if sp=="test" and metric_name=="forest_iou" and (scene,region) in keys[:3]:
                        print(m,scene,region,f"{mean(before):.2f} -> {mean(after):.2f} ({mean(delta):+.2f})",flush=True)
    p=HERE/"FLAIR-HUB_主实验独立测试与S3回执_完整结果.zip"
    tmp=p.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n,b in all_files.items(): z.writestr(n,b)
        z.writestr("三种子温和训练前后汇总.csv",encode(headline))
        z.writestr("逐种子云量分档与配对指标.csv",detail)
        for n in ("flair_main_frozen_candidates.json","FLAIR-HUB_正式实验冻结说明.md",
                  "FLAIR-HUB_官方划分空间重叠核查.csv","flair_formal_train.py","flair_formal_stage.py"):
            z.write(HERE/n,n)
        z.write(Path(__file__),Path(__file__).name)
    with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
    tmp.replace(p)
    print(p,flush=True)

if __name__=="__main__":
    main()
