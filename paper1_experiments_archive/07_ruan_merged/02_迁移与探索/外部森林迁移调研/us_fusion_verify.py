"""Verify all published US ablation artifacts and independently recompute F1."""
import csv
import gzip
import io
import json
import statistics
import zipfile
from pathlib import Path

from us_eval import RELEASE_SHA, download
from us_full import dump, put
from us_fusion_route import CONTROL, KEY, RESULT_DIR, SCOPES, VARIANTS, contrasts

def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

def data_f1(row):
    tp,fp,fn,pixels=row
    assert 0<=tp+fp+fn<=pixels
    return 200*tp/(2*tp+fp+fn)

def verify():
    receipt=json.loads((RESULT_DIR/"done.json").read_bytes())
    summary=json.loads(download(receipt[0],receipt[2]))
    artifacts={key.removeprefix(KEY):download(key,digest)
               for key,n,digest,*_ in summary["artifacts"]}
    for key,n,*_ in summary["artifacts"]:
        assert len(artifacts[key.removeprefix(KEY)])==n
    with zipfile.ZipFile(io.BytesIO(artifacts["results.zip"])) as archive:
        assert archive.testzip() is None and set(archive.namelist())==set(artifacts)-{"results.zip"}
        for name in archive.namelist():
            assert archive.read(name)==artifacts[name]
    release=json.loads(download("release/summary.json",RELEASE_SHA))
    assert release==json.loads(artifacts["source_release.json"])
    key,_,digest,*_=next(r for r in release["artifacts"] if r[0]=="release/plan.json.gz")
    plan=json.loads(gzip.decompress(download(key,digest)))
    counts=json.loads(gzip.decompress(artifacts["site_counts.json.gz"]))
    assert counts.keys()==plan.keys()
    report={(r["cohort"],r["slice"],r["method"]):r for r in csv_rows(artifacts["metrics.csv"])}
    reported_seed={(r["cohort"],r["slice"],r["method"],int(r["seed"])):r for r in csv_rows(artifacts["by_seed.csv"])}
    reported_contrast={(r["cohort"],r["slice"],r["contrast"]):r for r in csv_rows(artifacts["contrasts.csv"])}
    sizes={r["cohort"]:r for r in csv_rows(artifacts["cohorts.csv"])}
    for site,item in counts.items():
        assert item['pairs']==len(plan[site]['rows'])
        for i,arr in enumerate(item['counts']):
            assert arr[-1]==arr[3 if i==0 else -2]
    raw_deltas={}
    base_receipt_key,_,base_receipt_sha,*_=json.loads(Path("us21/zero_transfer_v1/done.json").read_bytes())
    base_summary=json.loads(download(base_receipt_key,base_receipt_sha))
    baseline={(r["cohort"],r["slice"],r["method"]):r["forest_f1_pct"] for r in base_summary["metrics"]}
    assert len(counts)==1045 and len(report)==2*len(SCOPES)*len(VARIANTS)
    assert len(reported_seed)==3*len(report)
    recipes=contrasts()
    assert len(reported_contrast)==2*len(SCOPES)*len(recipes)
    for cohort,keys in (
        ("all_1045",list(plan)),
        ("four_paired_seasons_560",[k for k,v in plan.items() if len({r["season"] for r in v["rows"]})==4])):
        pairs=sum(len(plan[k]["rows"]) for k in keys)
        assert (len(keys),pairs)==((1045,8373) if cohort=="all_1045" else (560,5172))
        assert (len(keys),pairs)==(int(sizes[cohort]["sites"]),int(sizes[cohort]["cloud_pairs"]))
        assert sum(counts[k]["pairs_guard"] for k in keys)==int(sizes[cohort]["guard_cloud_pairs"])
        assert sum(counts[k]["false_guard"] for k in keys)==int(sizes[cohort]["guard_false_sites"])
        for i,scope in enumerate(SCOPES):
            means={}
            for j,method in enumerate(VARIANTS):
                seeds=[]
                for k in range(3):
                    totals=tuple(map(sum,zip(*(counts[site]["counts"][i][j][k] for site in keys))))
                    row=reported_seed[cohort,scope,method,k+13]
                    assert totals==tuple(int(row[name]) for name in ("tp","fp","fn","pixels"))
                    score=data_f1(totals)
                    assert abs(score-float(row["F1_pct"]))<1e-10
                    seeds.append(score)
                means[method]=statistics.mean(seeds)
            for method,value in means.items():
                result=report[cohort,scope,method]
                assert abs(value-float(result["forest_F1_pct"]))<1e-10
                for key,reference in (("vs_DualSup_mask_pp",CONTROL),("vs_simple_partition_pp","FSG_000"),("vs_A_pp","A_raw")):
                    assert abs(value-means[reference]-float(result[key]))<1e-10
            for name,recipe in recipes.items():
                reconstructed=sum(means[m]*float(w) for m,w in zip(VARIANTS,recipe))
                assert abs(reconstructed-float(reported_contrast[cohort,scope,name]["delta_pp"]))<1e-10
            if scope!="false_cloud":
                for method in ("A","DualSup","CACstar"):
                    delta=means[method+"_raw"]-baseline[cohort,scope,method]
                    assert abs(delta)<.015,(cohort,scope,method,delta)
                    raw_deltas["/".join((cohort,scope,method))]=delta
            if scope=="covered":
                for fsg in (0,1,4,5):
                    left,right=f"FSG_{fsg:03b}",f"FSG_{fsg+2:03b}"
                    assert means[left]==means[right]
            if scope=="clear":
                assert all(means["A_raw"]==means[f"FSG_{code:03b}"] for code in range(8))
    checked=dict(status="verified",method_rows=len(report),seed_rows=len(reported_seed),contrast_rows=len(reported_contrast),
                 results_summary_receipt=receipt,raw_baseline_replay_delta_pp=raw_deltas,
                 max_abs_raw_baseline_delta_pp=max(map(abs,raw_deltas.values())))
    check_receipt=put(KEY+"verification.json",dump(checked))
    (RESULT_DIR/"verify_receipt.json").write_bytes(dump(check_receipt))
    print("VERIFIED",check_receipt,dump(checked).decode(),flush=True)

if __name__=="__main__":
    verify()
