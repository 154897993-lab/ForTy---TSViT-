"""Verify PASTIS Stage 0 artifacts before handing them off for G0 review."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def rows(path):
    with path.open(newline="",encoding="utf8") as file:
        return list(csv.DictReader(file))

def load(path):
    return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--proxy",type=Path,required=True)
    a=p.parse_args()
    root=a.output
    audit=load(root/"stage0_audit.json")
    assert audit["patches"]==2433 and audit["proxy_sha256"]==sha(a.proxy)
    assert audit["nonfinite_count"]==0 and audit["training_metric"]=="validation_mIoU"
    assert audit["pastis_test_evaluated"] is False and audit["forty_test_accessed"] is False
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        assert sha(root/name)==digest,name
    base=rows(root/"cache_sha256.csv")
    assert len(base)==2433 and len({r["patch_id"] for r in base})==2433
    pids={r["patch_id"] for r in base}
    stats={f:np.zeros((3,44),dtype=np.float64) for f in range(1,6)}
    folds_by_id={}
    for index,r in enumerate(base,1):
        path=root/"cache"/(r["patch_id"]+".npz")
        assert sha(path)==r["sha256"],path
        with np.load(path,allow_pickle=False) as data:
            clean,cloud,label=data["clean"],data["cloud"],data["label"]
            present=data["season_present"]
            assert clean.shape==cloud.shape==(44,128,128) and clean.dtype==cloud.dtype==np.float16
            assert label.shape==(128,128) and label.dtype==np.uint8 and label.max()<=18
            assert np.isfinite(clean).all() and np.isfinite(cloud).all()
            assert present.shape==(4,) and present.dtype==bool
            bands=present.repeat(11)
            assert np.count_nonzero(clean[~bands])==np.count_nonzero(cloud[~bands])==0
            assert str(int(data["patch_id"]))==r["patch_id"]
            fold=int(data["fold"]);folds_by_id[r["patch_id"]]=fold
            scaled=clean.astype(np.float64).reshape(44,-1)
            stats[fold]+=np.stack((bands*16384,scaled.sum(axis=1),(scaled*scaled).sum(axis=1)))
        if index%400==0:
            print(f"Verified {index}/{len(base)} caches",flush=True)

    test_seals=load(root/"test_manifest_lock.json")["files"]
    test_ids=[]
    for run in range(1,6):
        manifests={part:rows(root/f"fold{run}_{part}.csv") for part in ("train","val","test")}
        ids={part:{r["patch_id"] for r in part_rows} for part,part_rows in manifests.items()}
        assert sum(map(len,ids.values()))==2433 and set().union(*ids.values())==pids
        test_ids.extend(ids["test"])
        norm=load(root/f"fold{run}_norm_stats.json")
        assert norm["source"]==f"fold{run}_train.csv" and norm["source_sha256"]==sha(root/norm["source"])
        assert {folds_by_id[i] for i in ids["train"]}==set(norm["train_folds"])
        assert ids["train"]=={i for i,f in folds_by_id.items() if f in norm["train_folds"]}
        count,total,square=np.sum([stats[f] for f in norm["train_folds"]],axis=0)
        mean=total/count
        std=np.sqrt(np.maximum(square/count-mean*mean,0))
        assert np.array_equal(norm["count"],count)
        assert np.allclose(norm["mean"],mean,rtol=1e-11,atol=1e-11)
        assert np.allclose(norm["std"],std,rtol=1e-11,atol=1e-11)
        locked=root/f"fold{run}_test.csv"; recorded=test_seals[locked.name]
        assert locked.stat().st_mode&0o222==0 and recorded["mtime_ns"]==locked.stat().st_mtime_ns
        assert sha(locked)==recorded["sha256"]
    assert len(test_ids)==len(set(test_ids))==2433
    receipt=dict(stage="data",status="verified_for_G0_review",cache_hashes_verified=2433,
                 all_44_channel_inputs=True,finite=True,train_only_fold_norms_recomputed=5,
                 sealed_fold_test_manifests=5,pastis_test_evaluated=False,forty_official_test_accessed=False)
    (root/"stage0_verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=="__main__":
    main()

