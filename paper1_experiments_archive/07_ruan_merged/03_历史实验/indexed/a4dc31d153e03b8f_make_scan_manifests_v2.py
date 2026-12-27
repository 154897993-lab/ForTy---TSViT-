"""Relock the 45-job 19,661-sample ForTy scan with explicit scene eligibility."""
import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil

COVERAGES=(20,40,60,80)
ALPHAS=(25,35,50,60,75,85,90)
SEEDS=(20261201,20261202,20261203)
ANCHOR=(40,60)
VAL="9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
V1_VAR_SHA="a0248e83fa561bfbc63080efc5a598ff34854c82c933870129314ffa02cc3d36"
S3_PROTOCOL="frozen S3 geometry isolated from the S2 feasibility check"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def decimal(p):
    return f"{p/100:.2f}"

def config(cov):
    return dict(S1="evaluate",S2="N/A" if cov==80 else "evaluate",S3="evaluate",
                F_cloud="N/A" if cov==80 else "mean(S1,S2,S3)")

def write(path, rows):
    with path.open("w",encoding="utf8",newline="") as sink:
        writer=csv.DictWriter(sink,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def row(part,cov,alpha,seed):
    return dict(part=part,coverage=decimal(cov),alpha_op=decimal(alpha),cloud_seed=seed,
                **config(cov),S3_geometry=S3_PROTOCOL if cov==80 else "frozen paired engine")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    previous=json.loads((a.previous/"scan_lock.json").read_text())
    assert previous["validation_manifest_sha256"]==VAL
    rand="val_19661_val_rand.csv"
    assert sha(a.previous/rand)==V1_VAR_SHA
    coords=tuple(product(COVERAGES,ALPHAS))
    curve=[(c,x) for c,x in coords if (c==40 or x==60) and (c,x)!=ANCHOR]
    grid=[(c,x) for c,x in coords if c!=40 and x!=60]
    jobs=[row("curve",c,x,seed) for seed in SEEDS for c,x in curve]
    jobs.extend(row("heatmap",c,x,SEEDS[0]) for c,x in grid)
    assert len(jobs)==45 and len({(j["coverage"],j["alpha_op"],j["cloud_seed"]) for j in jobs})==45
    assert sum(j["F_cloud"]=="N/A" for j in jobs)==9
    table=[row("reuse_frozen_anchor" if (c,x)==ANCHOR else "appendix_grid",c,x,SEEDS[0]) for c,x in coords]
    assert len(table)==28 and sum(j["S2"]=="N/A" for j in table)==7

    a.output.mkdir(exist_ok=True,parents=True)
    write(a.output/"val_19661_scan45.csv",jobs)
    write(a.output/"val_19661_appendix_grid.csv",table)
    shutil.copyfile(a.previous/rand,a.output/rand)
    inputs=("val_19661_scan45.csv","val_19661_appendix_grid.csv",rand)
    lock=dict(split="validation",validation_rows=19661,validation_manifest_sha256=VAL,
              curve_jobs=27,heatmap_jobs=18,supplemental_grid_rows=28,
              cloud_seeds=SEEDS,heatmap_seed=SEEDS[0],
              main_coverage_plot=dict(fixed_alpha_op="0.60",scenes=["S1","S3"],coverage=[decimal(c) for c in COVERAGES]),
              missing_at_80_percent=["S2","F_cloud"],completed_anchor=[decimal(n) for n in ANCHOR],
              S3_high_coverage_protocol=S3_PROTOCOL,
              official_test_accessed=False,files={name:sha(a.output/name) for name in inputs})
    for name in ("val_rand_ranges","val_rand_sampler","rand_rows"):
        lock[name]=previous[name]
    (a.output/"scan_lock.json").write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8",newline="\n")
    (a.output/"SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name,digest in lock["files"].items()),
                                     encoding="utf8",newline="\n")
    print(json.dumps(lock,indent=2))

if __name__=="__main__":
    main()
