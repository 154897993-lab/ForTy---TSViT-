"""Frozen ForTy evaluation on the released 2021 US NLCD cohort."""
import collections
import csv
import gzip
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from us_full import anchors, atomic, bands, bucket, dump, forest, hashlib, prefix, put, s
from us_full import R as DATA

ROOT = Path.cwd()
OUTPUT = DATA / "zero_transfer_v1"
OUTPUT.mkdir(exist_ok=True)
OUT_KEY = "zero_transfer_v1/"
RELEASE_SHA = "6ead05e983c645445884774b6aee2307939ac39bcb36fa0c07c63c00f1469e87"
WEIGHT_LIST_SHA = "12aa164f7807820f6dadee9686e84b9e5331f94ec89adab62086c6ebd63439e7"
ENGINE_SHA = "8249aa43cb3455c92173fed754144923f8b1647588f95bc2c74458c5197674e7"
SEASONS = tuple(anchors)
METHODS = ("A", "DualSup", "CACstar")
SUBSETS = ("all_1045", "four_paired_seasons_560")
SLICES = ("clear", "cloudy", "covered")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def download(key, digest):
    data = s.get_object(Bucket=bucket, Key=prefix+key)["Body"].read()
    if sha(data) != digest:
        raise ValueError(f"SHA-256 mismatch for {key}")
    return data


def publish(name, blob):
    atomic(OUTPUT / name, blob)
    return put(OUT_KEY+name, blob)


def prepare():
    release = download("release/summary.json", RELEASE_SHA)
    counts = json.loads(release)
    assert (counts["sites"], counts["observations"], counts["cloud"], counts["four_paired_seasons"]) == (1045, 12553, 8373, 560)
    key, _, digest, *_ = next(o for o in counts["artifacts"] if o[0]=="release/plan.json.gz")
    plan = json.loads(gzip.decompress(download(key, digest)))
    assert len(plan)==1045 and sum(len(v["inputs"]) for v in plan.values())==12553
    weights = (ROOT / "strict_main_with_gcs" / "weights.json").read_bytes()
    assert sha(weights)==WEIGHT_LIST_SHA
    home = ROOT.parent / "flair-direct-seed13"
    assert sha((home / "six_eval.py").read_bytes())==ENGINE_SHA
    os.chdir(home)
    sys.path.insert(0, str(home))
    import six_eval as engine
    os.chdir(ROOT)
    assert set(engine.M)==set(json.loads(weights))
    weight_audit = {}
    for model, (filename, expected, seed, norm) in json.loads(weights).items():
        actual = sha((home / filename).read_bytes())
        assert actual==expected and not engine.M[model].training
        weight_audit[model] = dict(path=filename, sha256=actual, seed=seed, norm_sha256=norm)
    provenance = dict(data_release_sha256=RELEASE_SHA, data_plan_sha256=digest,
                      previous_weights_manifest_sha256=WEIGHT_LIST_SHA,
                      engine_sha256=ENGINE_SHA, script_sha256=sha(Path(__file__).read_bytes()),
                      gpu=engine.torch.cuda.get_device_name(), torch=engine.torch.__version__,
                      weights=weight_audit, seed_order=list(engine.M),
                      inference_batch=4, seeds_per_method=[13,14,15])
    expected = dump(provenance)
    stamp = OUTPUT / "provenance.json"
    assert not stamp.exists() or stamp.read_bytes()==expected
    publish("provenance.json", expected)
    publish("evaluate.py", Path(__file__).read_bytes())
    publish("source_release.json", release)
    print("INPUT VERIFIED", len(plan), provenance["gpu"], list(engine.M), flush=True)
    return engine, plan, provenance


def load_site(job):
    site, plan, normalize = job
    images, masks = {}, {}
    labels = None
    for day,(key,h,source) in plan["inputs"].items():
        with np.load(io.BytesIO(download(key,h)), allow_pickle=False) as chip:
            dn, mask = chip["dn"], chip["scl"]
            assert key==f"chips/{site}/{day}.npz"
            assert str(chip["date"])==day and str(chip["source"])==source
            assert chip["bands"].tolist()==bands and dn.shape==(10,264,264)
            assert dn.dtype==np.uint16 and dn.min()>0 and mask.shape==(264,264)
            assert int(chip["epsg"])==plan["epsg"]
            assert list(chip["transform"])==[10,0,plan["x"],0,-10,plan["y"]]
            offset = int(chip["boa_offset_subtract"])
            assert offset==plan["offset_subtract"][day] and offset in (0,1000)
            target = forest(chip["nlcd"])
            assert np.array_equal(target,chip["forest_type"])
            assert labels is None or np.array_equal(labels,target)
            labels = target
            index = int(day[5:7])%12//3
            images[day] = normalize(dn.astype(np.float32)-offset,index)
            if day in plan["clear"].values():
                assert str(chip["kind"])=="clear" and np.isin(mask,[4,5,6]).all()
            else:
                assert str(chip["kind"])=="cloud" and not np.isin(mask,[0,1,11]).any()
                mask = np.isin(mask,[8,9,10])
                assert .1<=mask.mean()<=.75
                masks[day]=mask
    assert len(images)==4+len(plan["rows"])
    dates = tuple(plan["clear"][k] for k in SEASONS)
    tensors = [np.concatenate([images[d] for d in dates])]
    covered = []
    for row in sorted(plan["rows"], key=lambda r:(r["gap"],r["cloud"])):
        index = SEASONS.index(row["season"])
        assert dates[index]==row["clear"] and int(row["cloud"][5:7])%12//3==index
        cloud_dates = list(dates)
        cloud_dates[index]=row["cloud"]
        tensors.append(np.concatenate([images[d] for d in cloud_dates]))
        covered.append(masks[row["cloud"]])
        assert abs(100*covered[-1].mean()-row["cloud_pct"])<1e-8
    return site, tensors, labels, covered


def evaluate(engine, loaded, compare=None):
    site, tensors, labels, masks = loaded
    shape = (len(engine.M),4)
    totals = {name:np.zeros(shape,np.int64) for name in SLICES}

    def accumulate(name, predictions, target):
        tp = (predictions & target).sum(axis=1)
        totals[name] += np.stack([tp,predictions.sum(axis=1)-tp,
                                  int(target.sum())-tp,np.full(shape[0],target.size)],axis=1)

    for start in range(0,len(tensors),4):
        inputs = np.stack([engine.pad(v) for v in tensors[start:start+4]])
        predicted = engine.predict(inputs)[:, :, :264, :264]
        assert predicted.dtype==np.bool_
        for i in range(predicted.shape[1]):
            j=start+i
            p=predicted[:,i]
            if j==0:
                accumulate("clear",p.reshape(len(engine.M),-1),labels.ravel())
            else:
                accumulate("cloudy",p.reshape(len(engine.M),-1),labels.ravel())
                accumulate("covered",p[:,masks[j-1]],labels[masks[j-1]])
    result = {k:v.tolist() for k,v in totals.items()}
    if compare is not None:
        assert result==compare
    for name, counts in totals.items():
        assert np.all(counts>=0) and np.all(counts[:,0:3].sum(1)<=counts[:,3]), (site,name)
    return site, result


def csv_bytes(columns, rows):
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(columns)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def f1(stats):
    tp, fp, fn, _ = np.moveaxis(stats,-1,0)
    return 100.*(2*tp)/(2*tp+fp+fn)


def finish(plan, names):
    stats = {site:json.loads((OUTPUT/(site+".json")).read_bytes()) for site in plan}
    cohorts = dict(zip(SUBSETS, [list(plan), [k for k,v in plan.items() if len({r["season"] for r in v["rows"]})==4]]))
    assert [len(x) for x in cohorts.values()]==[1045,560]
    method_idx = [[names.index(name+str(seed)) for seed in (13,14,15)] for name in METHODS]
    metrics=[]; seed_rows=[]; cohort_rows=[]
    rng=np.random.default_rng(13)
    for cohort, sites in cohorts.items():
        block_ids = sorted({tuple(plan[k]["group"]) for k in sites})
        block_index = {b:i for i,b in enumerate(block_ids)}
        pairs=sum(len(plan[k]["rows"]) for k in sites)
        cohort_rows.append([cohort,len(sites),len(block_ids),pairs,len(sites)*4+pairs])
        for part in SLICES:
            blocks = np.zeros((len(block_ids),9,4),np.int64)
            for site in sites:
                blocks[block_index[tuple(plan[site]["group"])]] += stats[site][part]
            sums = blocks.sum(0)
            if part!="covered":
                assert (sums[:,3]==(len(sites) if part=="clear" else pairs)*264**2).all()
            else:
                assert (sums[:,3]<pairs*264**2).all()
                expected_cover=round(sum(float(row["cloud_pct"])*264**2/100 for site in sites for row in plan[site]["rows"]))
                assert int(sums[0,3])==expected_cover
            scores=f1(sums)
            assert np.isfinite(scores).all()
            averages=[scores[ids].mean() for ids in method_idx]
            for i,name in enumerate(names):
                seed_rows.append([cohort,part,name,*sums[i].tolist(),scores[i]])
            boot=[]
            for _ in range(50):
                sample=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=100)
                totals=(sample @ blocks.reshape((len(blocks),-1))).reshape((-1,9,4))
                seed_scores=f1(totals)
                means=np.stack([seed_scores[:,ids].mean(-1) for ids in method_idx],axis=1)
                boot.append(means-means[:,:1])
            lower,upper=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)
            for i,name in enumerate(METHODS):
                metrics.append([cohort,part,name,len(sites),len(blocks),averages[i],
                                averages[i]-averages[0],scores[method_idx[i]].std(ddof=1),lower[i],upper[i]])
    metrics_cols=["cohort","slice","method","sites","blocks","forest_f1_pct","vs_A_pp","seed_sd_pp","paired_block_delta_ci95_low_pp","paired_block_delta_ci95_high_pp"]
    files={
        "metrics.csv":csv_bytes(metrics_cols,metrics),
        "by_seed.csv":csv_bytes(["cohort","slice","model","tp","fp","fn","pixels","forest_f1_pct"],seed_rows),
        "cohorts.csv":csv_bytes(["cohort","sites","blocks","cloud_pairs","unique_site_dates"],cohort_rows),
        "site_counts.json.gz":gzip.compress(dump(stats),mtime=0),
        "README.txt":(
            "Zero-training cross-dataset transfer of the original ForTy A, DualSup, and CAC* three seeds.\n"
            "The US reference is USGS Annual NLCD forest classes 41-43, mapped from native 30 m to the S2 10 m grid.\n"
            "Use four fixed clear season dates per site, concatenate winter, spring, summer and fall. Cloud tests replace only the paired season with one real-cloud date.\n"
            "The 560-site subset has at least one strict clear-cloud pair in each of the four seasons. Individual cloud tests still replace a single season at a time.\n"
            "Use source Collection 1 offset once and unchanged ForTy normalization, padding and argmax. Output classes 0 and 1 are merged as forest.\n"
            "Clear is evaluated once per site; cloudy uses the whole chip per pair; covered uses only SCL 8/9/10 pixels of that pair.\n"
            "Pool pixel TP/FP/FN within slice and seed to calculate binary forest F1. Average the three seed-specific F1s equally. Differences against A are in percentage points.\n"
            "Confidence intervals use 5000 paired spatial bootstrap draws of the 1-degree cells and keep the three training seeds fixed. The 560 sites are nested in the 1045 sites.\n"
            "No training, checkpoint selection, or target-set tuning. Input release receipts are under release/.\n"
        ).encode(),
    }
    receipts=[publish(name,blob) for name,blob in files.items()]
    for name in ["source_release.json","provenance.json","evaluate.py"]:
        blob=(OUTPUT/name).read_bytes()
        receipts.append(put(OUT_KEY+name,blob))
    receipt_csv=csv_bytes(["relative_key","bytes","sha256","etag","put_request","get_request"],receipts)
    receipts.append(publish("artifact_receipts.csv",receipt_csv))
    bundle=io.BytesIO()
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as archive:
        for name in list(files)+["source_release.json","provenance.json","evaluate.py","artifact_receipts.csv"]:
            archive.writestr(name,(OUTPUT/name).read_bytes())
    receipts.append(publish("results.zip",bundle.getvalue()))
    summary = dict(cohorts=[dict(zip(["cohort","sites","blocks","pairs","site_dates"],row)) for row in cohort_rows],
                   metrics=[dict(zip(metrics_cols,row)) for row in metrics],artifacts=receipts,
                   input_release_sha256=RELEASE_SHA)
    receipt=publish("summary.json",dump(summary))
    atomic(OUTPUT/"done.json",dump(receipt))
    print("RESULTS",json.dumps(summary["cohorts"]),flush=True)
    print("FINAL",receipt,flush=True)


def main():
    engine, plan, provenance = prepare()
    jobs=[(site,value,engine.norm) for site,value in sorted(plan.items()) if not (OUTPUT/(site+".json")).is_file()]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for first in range(0,len(jobs),12):
            # Prefetch the next group while the current one is using the GPU.
            if first==0:
                tasks=[pool.submit(load_site,job) for job in jobs[:12]]
            current=tasks
            tasks=[pool.submit(load_site,job) for job in jobs[first+12:first+24]]
            for task in current:
                loaded=task.result()
                site, result=evaluate(engine,loaded)
                atomic(OUTPUT/(site+".json"),dump(result))
            completed=len(plan)-len(jobs)+min(first+12,len(jobs))
            print("PROGRESS",completed,len(plan),"elapsed",round(time.monotonic()-start,1),flush=True)
    finish(plan, provenance["seed_order"])


if __name__=="__main__":
    main()
