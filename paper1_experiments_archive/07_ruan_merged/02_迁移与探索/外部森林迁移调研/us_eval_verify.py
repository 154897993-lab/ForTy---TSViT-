"""Read back the published US evaluation, recompute results, and replay the old scorer."""
import csv
import gzip
import io
import json
import statistics
import zipfile

from us_eval import ROOT, OUTPUT, OUT_KEY, METHODS, SLICES, SUBSETS, RELEASE_SHA, download
from us_full import dump, put

def ratio(tp, fp, fn):
    return 200 * tp / (2 * tp + fp + fn)

def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

def check():
    receipt=json.loads((OUTPUT/"done.json").read_bytes())
    published=json.loads(download(receipt[0],receipt[2]))
    blobs={key.removeprefix(OUT_KEY):download(key,digest)
           for key,size,digest,*_ in published["artifacts"]}
    for key,size,*_ in published["artifacts"]:
        assert len(blobs[key.removeprefix(OUT_KEY)])==size
    with zipfile.ZipFile(io.BytesIO(blobs["results.zip"])) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(blobs)-{"results.zip"}
        for name in z.namelist():
            assert z.read(name)==blobs[name]
    assert published["input_release_sha256"]==RELEASE_SHA
    release=json.loads(blobs["source_release.json"])
    key, _, digest, *_ = next(obj for obj in release["artifacts"] if obj[0]=="release/plan.json.gz")
    plan=json.loads(gzip.decompress(download(key,digest)))
    counts=json.loads(gzip.decompress(blobs["site_counts.json.gz"]))
    assert plan.keys()==counts.keys()
    order=json.loads(blobs["provenance.json"])["seed_order"]
    seed_rows={(r["cohort"],r["slice"],r["model"]):r for r in read_csv(blobs["by_seed.csv"])}
    rows={(r["cohort"],r["slice"],r["method"]):r for r in read_csv(blobs["metrics.csv"])}
    site_lists=[list(plan),[k for k,v in plan.items() if {r["season"] for r in v["rows"]}=={"winter","spring","summer","fall"}]]
    assert list(map(len,site_lists))==[1045,560] and len(rows)==18 and len(seed_rows)==54
    for cohort, sites in zip(SUBSETS,site_lists):
        for mode in SLICES:
            scores={}
            for i,model in enumerate(order):
                totals=tuple(map(sum,zip(*(counts[site][mode][i] for site in sites))))
                reported=seed_rows[cohort,mode,model]
                assert totals==tuple(int(reported[k]) for k in ["tp","fp","fn","pixels"])
                scores[model]=ratio(*totals[:3])
                assert abs(scores[model]-float(reported["forest_f1_pct"]))<1e-10
            means={m:statistics.mean(scores[m+str(k)] for k in [13,14,15]) for m in METHODS}
            for method in METHODS:
                item=rows[cohort,mode,method]
                assert abs(means[method]-float(item["forest_f1_pct"]))<1e-10
                assert abs(means[method]-means["A"]-float(item["vs_A_pp"]))<1e-10
    # The previous European scoring implementation expects the external data in its load format.
    # Exercise its unchanged score on one site in each cohort using the official US inputs.
    import eu_eval as old
    import os
    os.chdir(ROOT)
    import numpy as np
    tests=[site_lists[1][0],next(site for site in reversed(site_lists[0]) if site not in set(site_lists[1]))]
    max_unaligned_count_difference=0
    original_predict=old.E.predict
    for site in tests:
        row=plan[site]
        images={};masks={};label=None;offsets={}
        for day,(key,digest,url) in row["inputs"].items():
            with np.load(io.BytesIO(download(key,digest)),allow_pickle=False) as chip:
                off=int(chip["boa_offset_subtract"])
                assert off==old.offset(url),url
                offsets[day]=off
                images[day]=old.E.norm(chip["dn"].astype(np.float32)-off,int(day[5:7])%12//3)
                masks[day]=chip["scl"]
                label=chip["forest_type"]
        original=old.score(row,(images,masks,label,offsets))["metrics"]
        max_unaligned_count_difference=max(max_unaligned_count_difference,
            max(int(np.max(np.abs(np.asarray(original[part])-np.asarray(counts[site][part])))) for part in SLICES))
        # The old scorer also predicts multi-cloud diagnostics. They may fill the
        # final primary batch and trigger a different CUDA convolution algorithm.
        # Preserve the old metric code and align the primary batch size for this comparison.
        primary_remaining=1+len(row["rows"])
        def aligned_predict(batch):
            nonlocal primary_remaining
            primary=max(0,min(len(batch),primary_remaining))
            primary_remaining-=primary
            if 0<primary<len(batch):
                return np.concatenate((original_predict(batch[:primary]),original_predict(batch[primary:])),axis=1)
            return original_predict(batch)
        old.E.predict=aligned_predict
        try:
            replay=old.score(row,(images,masks,label,offsets))["metrics"]
        finally:
            old.E.predict=original_predict
        assert primary_remaining==0
        assert all(replay[part]==counts[site][part] for part in SLICES),site
    result=dict(published_summary_receipt=receipt,all_artifacts_readback=True,
                seed_rows_reproduced=54,method_rows_reproduced=18,
                previous_scorer_batch_aligned_exact_match_sites=tests,
                previous_scorer_max_unaligned_pixel_count_difference=max_unaligned_count_difference,
                metrics=published["metrics"],
                cohorts=published["cohorts"])
    qc_receipt=put(OUT_KEY+"verification.json",dump(result))
    print(dump(dict(verification=qc_receipt,cohorts=result["cohorts"],
                    metrics=result["metrics"],results_zip=published["artifacts"][-1])).decode(),flush=True)

if __name__=="__main__":
    check()
