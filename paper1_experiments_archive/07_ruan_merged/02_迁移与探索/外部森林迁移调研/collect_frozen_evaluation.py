"""Collect the completed independent evaluation and recompute headline numbers."""
import csv
import hashlib
import io
from pathlib import Path
from statistics import mean, stdev
import sys
import tarfile
import zipfile
import random

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts

def site_bootstrap(raw, first="CAC*", second="A", count=2000):
    rows=list(csv.DictReader(io.StringIO(raw.decode())))
    comparisons=(("cloud","all"),("clear","0"))
    output=io.StringIO()
    writer=csv.writer(output)
    writer.writerow(["region","cloud_cover_lower_pct","shared_roi_count","mean_delta_pp","ci95_low_pp","ci95_high_pp"])
    for region,cover in comparisons:
        vector={}
        for r in rows:
            if r["region"]!=region or r["cover_low_pct"]!=cover or r["stage"]!="after" or r["method"] not in (first,second):
                continue
            v=tuple(int(r[k]) for k in ("fp","fn","tp"))
            if int(r["tn"])+sum(v):
                vector.setdefault(r["roi"],{})[(r["seed"],r["method"])]=v
        order=[(str(s),g) for s in (13,14,15) for g in (second,first)]
        sites=[tuple(table[k] for k in order) for table in vector.values() if all(k in table for k in order)]
        if not sites:
            continue
        def delta(sample):
            sums=[tuple(map(sum,zip(*values))) for values in zip(*sample)]
            iou=[tp/(fp+fn+tp) if fp+fn+tp else None for fp,fn,tp in sums]
            return 100*mean(c-a for a,c in zip(iou[::2],iou[1::2])) if all(v is not None for v in iou) else None
        rng=random.Random(13)
        replicates=sorted(v for _ in range(count) if (v:=delta(rng.choices(sites,k=len(sites)))) is not None)
        if replicates and (observed:=delta(sites)) is not None:
            lower,upper=(replicates[round((len(replicates)-1)*p)] for p in (.025,.975))
            writer.writerow([region,cover,len(sites),*[f"{v:.4f}" for v in (observed,lower,upper)]])
            print(f"{first} minus {second}",region,len(sites),f"{observed:+.2f} pp, ROI bootstrap [{lower:+.2f}, {upper:+.2f}]")
    return output.getvalue().encode("utf-8-sig")

def collect(ablation=False):
    remote = "external-forest-ablation-v1" if ablation else "external-forest-independent-v1"
    log = "ablation.log" if ablation else "eval-test-retry.log"
    cmd=f"""set -eu
cd /opt/dlami/nvme/{remote}
grep -q EVALUATION_S3_VERIFIED {log}
tar -chzf - test_summary.csv test_by_roi.csv test_receipt.txt frozen_evaluation.py external_pilot.py cloud_haze_v2.py used-rois.txt data/test_manifest.json {log}
"""
    raw=hosts.ssh(1,cmd)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        files={n:tar.extractfile(n).read() for n in tar.getnames()}
    receipt=files["test_receipt.txt"].decode()
    for path in ("test_by_roi.csv","test_summary.csv","frozen_evaluation.py","data/test_manifest.json","used-rois.txt"):
        assert hashlib.sha256(files[path]).hexdigest() in receipt,path
    rows=list(csv.DictReader(io.StringIO(files["test_summary.csv"].decode())))
    report=io.StringIO()
    writer=csv.writer(report)
    writer.writerow(["method","region","cloud_cover_lower_pct","roi_count","metric","before_mean_pct","after_mean_pct","change_pp","change_sd_pp"])
    groups=("ACloudAug","CACNoKL") if ablation else ("A","DualSup","CAC*")
    for group in groups:
        for region,cover in (("clear","0"),("cloud","all"),("full","all"),("thick","all"),("thin","all"),("shadow","all"),("paired_cloud","all"),("paired_clear","all")):
            for metric in ("tree_iou","miou"):
                before,after=[],[]
                for seed in ("13","14","15"):
                    matched=[r for r in rows if r["method"]==group and r["region"]==region and r["cover_low_pct"]==cover and r["seed"]==seed]
                    if len(matched)!=2 or any(not r[metric] for r in matched):
                        break
                    b,a=sorted(matched,key=lambda r:r["stage"],reverse=True)
                    before.append(float(b[metric])*100)
                    after.append(float(a[metric])*100)
                if len(before)!=3:
                    continue
                delta=[a-b for a,b in zip(after,before)]
                writer.writerow([group,region,cover,a["roi_count"],metric,*[f"{v:.4f}" for v in (mean(before),mean(after),mean(delta),stdev(delta))]])
                if metric=="tree_iou" and region in ("clear","cloud","full"):
                    print(group,region,a["roi_count"],f"{mean(before):.2f} -> {mean(after):.2f} ({mean(delta):+.2f} pp)")
    out=HERE/("CloudSEN12_普通云增强与去KL消融_结果与S3回执.zip" if ablation else "CloudSEN12_独立测试与S3回执.zip")
    if ablation:
        train_records={}
        for index,group in enumerate(groups):
            capsule=hosts.ssh(index,f"cd /opt/dlami/nvme/{remote} && tar czf - seed*/{group}.json seed*/{group}_receipt.txt ablation.log")
            with tarfile.open(fileobj=io.BytesIO(capsule)) as archive:
                for name in archive.getnames():
                    train_records[f"training/{group}/{name}"]=archive.extractfile(name).read()
        for group in groups:
            for seed in (13,14,15):
                stem=f"training/{group}/seed{seed}/{group}"
                assert hashlib.sha256(train_records[stem+".json"]).hexdigest() in train_records[stem+"_receipt.txt"].decode()
        files.update(train_records)
        with zipfile.ZipFile(HERE/"CloudSEN12_独立测试与S3回执.zip") as original:
            baseline=original.read("test_by_roi.csv")
        combined=baseline.rstrip()+b"\n"+files["test_by_roi.csv"].split(b"\n",1)[1]
        intervals=site_bootstrap(combined,"CAC*","CACNoKL")
        aug_intervals=site_bootstrap(combined,"DualSup","ACloudAug")
    else:
        intervals=site_bootstrap(files["test_by_roi.csv"])
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        for p,b in files.items():
            z.writestr(p,b)
        z.writestr("three_seed_independent_summary.csv",report.getvalue().encode("utf-8-sig"))
        z.writestr("cacstar_vs_no_kl_roi_bootstrap.csv" if ablation else "cacstar_vs_a_roi_bootstrap.csv",intervals)
        if ablation:
            z.writestr("dualsup_vs_random_cloud_roi_bootstrap.csv",aug_intervals)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    print(out)

if __name__=="__main__":
    collect("--ablation" in sys.argv[1:])
