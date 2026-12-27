"""Recompute external test results and archive readback receipts."""
import csv
from collections import defaultdict
import io
import json
import hashlib
from pathlib import Path
from statistics import mean, stdev
import subprocess
import time
import zipfile
from test_score_helpers import scores, encode

sha="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
base="s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/long100-v1/"+sha
def fetch(url):
    return subprocess.check_output(["aws","s3","cp",url,"-","--only-show-errors"],stderr=subprocess.PIPE,timeout=90)
def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def main():
    manifest=Path("formal_manifest.json").read_bytes()
    assert digest(manifest)==sha
    files={}
    for group in ("A","DualSup","CACstar"):
        for seed in (13,14,15):
            key=f"{group}/seed{seed}"
            tag=f"{base}/{key}/external-test"
            for attempt in range(360):
                try:
                    raw=fetch(tag+"/test_receipt.txt")
                    break
                except subprocess.SubprocessError:
                    time.sleep(30)
            else:
                raise RuntimeError(f"Missing test receipt for {key}")
            items=dict((url,h) for h,url in (line.split() for line in raw.decode().splitlines()))
            assert set(items)=={tag+"/test_before.csv",tag+"/test_after.csv"}
            for stage in ("before","after"):
                name=f"test_{stage}.csv"
                data=fetch(tag+"/"+name)
                assert digest(data)==items[tag+"/"+name]
                rows=list(csv.DictReader(io.StringIO(data.decode())))
                assert all((r["method"],r["seed"],r["stage"],r["split"])==(group,str(seed),stage,"test") for r in rows)
                files[key+"/"+name]=data
            files[key+"/test_receipt.txt"]=raw
            files[key+"/valid_receipt.txt"]=fetch(f"{base}/{key}/valid_receipt.txt")
            print("CHECKED_TEST",key,flush=True)
    detail,_=scores(files,json.loads(manifest))
    by=defaultdict(dict)
    for group,seed,stage,_,scene,band,region,n,*counts,forest,miou in detail:
        for metric,value in (("forest_iou",forest),("miou",miou)):
            if value is not None:
                by[group,scene,band,region,metric][seed,stage]=(100*value,n,sum(counts))
    summary=[["method","scene","cloud_bin_lower","region","metric","paired_seed_count","roi_count","pixel_count","before_mean_pct","after_mean_pct","delta_pp","delta_sd_pp"]]
    for key,values in sorted(by.items()):
        seeds=[str(s) for s in (13,14,15) if (str(s),"before") in values and (str(s),"after") in values]
        if not seeds:
            continue
        before=[values[s,"before"][0] for s in seeds]
        after=[values[s,"after"][0] for s in seeds]
        delta=[b-a for a,b in zip(before,after)]
        summary.append([*key,len(seeds),*values[seeds[0],"before"][1:],mean(before),mean(after),mean(delta),stdev(delta) if len(delta)>1 else ""])
    files["test_summary.csv"]=encode(summary)
    files["test_by_seed.csv"]=encode([["method","seed","stage","split","scene","cloud_bin_lower","region","roi_count","tn","fp","fn","tp","forest_iou","miou"],*detail])
    files["formal_manifest.json"]=manifest
    files["README.txt"]=(
        "FLAIR-HUB geographically held-out test, 1,500 observations across 520 ROIs. "
        "This split was previously evaluated in the short-training experiment. Weights were selected on validation only.\n"
        "Cloud bands for cloudy scenes: [0,5), [5,20), [20,40), [40,60), [60,80), [80,100] percent coverage. "
        "Pixel cloud mask uses cloud probability >=60, not optical thickness. "
        "Paired regions use identical valid pixels cloudy in one date and clear in the reference. "
        "IoU is pooled within each seed. Summary averages matched seed results. Undefined scores are omitted.\n"
    ).encode()
    for name in ("collect_flair_external_test.py","test_flair_long100.py","test_score_helpers.py","flair_formal_train.py"):
        files[name]=Path(name).read_bytes()
    out=Path("FLAIR_long100_external_test.zip")
    temp=out.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items():
            z.writestr(n,b)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
    temp.replace(out)
    url=base+"/summary/"+out.name
    subprocess.run(["aws","s3","cp",str(out),url,"--only-show-errors","--checksum-algorithm","SHA256"],check=True)
    assert digest(out.read_bytes())==digest(fetch(url))
    print("ZIP_VERIFIED",digest(out.read_bytes()),url,flush=True)

if __name__=="__main__":
    main()
