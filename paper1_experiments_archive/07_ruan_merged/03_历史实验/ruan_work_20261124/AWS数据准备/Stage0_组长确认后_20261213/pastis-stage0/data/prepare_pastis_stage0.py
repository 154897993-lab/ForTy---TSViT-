"""Build auditable CPU-only PASTIS views and five-fold files from the locked proxy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import stat
import zipfile

import boto3
from botocore.config import Config
import numpy as np

from compute_cloud_cover_proxy import (
    ARCHIVE_BYTES, BUCKET, EPS, KEY, META_SHA, PATH_PATTERN, SCALE, S3Seekable, sha,
)

FOLDS = (
    ((1, 2, 3), (4,), (5,)),
    ((2, 3, 4), (5,), (1,)),
    ((3, 4, 5), (1,), (2,)),
    ((4, 5, 1), (2,), (3,)),
    ((5, 1, 2), (3,), (4,)),
)
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
SEASONS = ("Sep-Nov", "Dec-Feb", "Mar-May", "Jun-Aug")
ANNOTATION = re.compile(r"(?:^|/)ANNOTATIONS/TARGET_(\d+)\.npy$")
FIELDS = ("patch_id", "fold", "cache_path", "cloud_cover_proxy", "low_cloud", "n_dates")
LABEL_MAPPING = "raw 0 background and raw 19 void -> internal 0 ignore; crops 1-18 unchanged"

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n",encoding="utf8")

def write_csv(path, fields, rows):
    with path.open("w", encoding="utf8", newline="") as handle:
        csvfile=csv.DictWriter(handle,fieldnames=fields,lineterminator="\n")
        csvfile.writeheader()
        csvfile.writerows(rows)

def read_proxy(path):
    result=defaultdict(list)
    with path.open(newline="",encoding="utf8") as source:
        for row in csv.DictReader(source):
            ratio=float(row["cloud_cover_proxy"])
            date=row["date"]
            assert re.fullmatch("[0-9]{8}",date) and 0<=ratio<=1
            assert np.isclose(ratio,int(row["cloud_pixels"])/int(row["total_pixels"]),rtol=0,atol=1e-12)
            result[int(row["patch_id"])].append((int(row["frame_index"]),date,ratio,int(row["fold"])))
    return result

def feature_image(encoded):
    img=encoded.astype(np.float32)/SCALE
    ndvi=np.clip((img[6]-img[2])/(img[6]+img[2]+EPS),-1.0,1.0)
    return np.concatenate((img,ndvi[None]),axis=0)

def stack_views(frames, indexed):
    clean=np.zeros((4,11,128,128),dtype=np.float32)
    cloud=np.zeros_like(clean)
    flags=np.zeros(4,dtype=bool)
    clean_dates=np.full((4,3),"",dtype="<U8")
    cloud_dates=np.full(4,"",dtype="<U8")
    cloud_ratios=[]
    season_rows=defaultdict(list)
    for frame_index,date,ratio,_ in indexed:
        month=int(date[4:6])
        assert 1<=month<=12
        season_rows[((month-9)%12)//3].append((frame_index,date,ratio))
    for season, values in season_rows.items():
        by_low=sorted(values,key=lambda v:(v[2],v[1],v[0]))
        clean_selection=by_low[:3]
        indices=[row[0] for row in clean_selection]
        clean[season]=feature_image(np.median(frames[indices],axis=0))
        clean_dates[season,:len(indices)]=[v[1] for v in clean_selection]
        pool=[v for v in values if 0.2<=v[2]<=0.6] or values
        frame_index,date,ratio=min(pool,key=lambda v:(-v[2],v[1],v[0]))
        cloud[season]=feature_image(frames[frame_index])
        cloud_dates[season]=date
        cloud_ratios.append(ratio)
        flags[season]=True
    assert cloud_ratios and np.isfinite(clean).all() and np.isfinite(cloud).all()
    ratio=float(np.mean(cloud_ratios))
    return clean.reshape(44,128,128),cloud.reshape(44,128,128),flags,clean_dates,cloud_dates,ratio

def manifests(output, entries, stats):
    inventory={}
    seals={}
    assigned_tests=[]
    for run,(train,val,test) in enumerate(FOLDS,1):
        grouped={part:[x for x in entries if x["fold"] in folds]
                 for part,folds in (("train",train),("val",val),("test",test))}
        all_ids=[{x["patch_id"] for x in rows} for rows in grouped.values()]
        assert not any(all_ids[i]&all_ids[j] for i,j in ((0,1),(0,2),(1,2)))
        assert len(set().union(*all_ids))==2433
        assigned_tests.extend(all_ids[2])
        for part,rows in grouped.items():
            path=output/f"fold{run}_{part}.csv"
            write_csv(path,FIELDS,rows)
            if part=="test":
                path.chmod(stat.S_IRUSR|stat.S_IRGRP|stat.S_IROTH)
                seals[path.name]={"sha256":sha(path),"mtime_ns":path.stat().st_mtime_ns,"patches":len(rows)}
        norm=np.sum([stats[f] for f in train],axis=0)
        count,total,square=norm
        assert np.all(count>0)
        mean=total/count
        std=np.sqrt(np.maximum(square/count-mean*mean,0))
        assert (std>0).all() and np.isfinite(std).all()
        write_json(output/f"fold{run}_norm_stats.json",
                   {"run":run,"source":f"fold{run}_train.csv","source_sha256":sha(output/f"fold{run}_train.csv"),
                    "train_folds":list(train),"train_patches":len(grouped["train"]),"view":"clean",
                    "missing_seasons":"excluded from estimates; keep zero when normalizing",
                    "count":count.astype(np.int64).tolist(),"mean":mean.tolist(),"std":std.tolist()})
        inventory[run]={part:len(rows) for part,rows in grouped.items()}
    assert len(assigned_tests)==len(set(assigned_tests))==2433
    write_json(output/"test_manifest_lock.json",{"files":seals,"pastis_test_evaluated":False})
    return inventory

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",type=Path,required=True)
    parser.add_argument("--proxy",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    assert sha(a.metadata)==META_SHA
    proxy_report=json.loads(a.proxy.with_name("cloud_cover_proxy_audit.json").read_text())
    assert proxy_report["csv_sha256"]==sha(a.proxy) and proxy_report["reflectance_divisor"]==SCALE
    rows=read_proxy(a.proxy)
    features=json.loads(a.metadata.read_text())["features"]
    metadata={int(f["properties"]["ID_PATCH"]):f["properties"] for f in features}
    assert len(features)==len(rows)==len(metadata)==2433 and set(rows)==set(metadata)
    assert sum(map(len,rows.values()))==proxy_report["frames"]
    output=a.output
    output.mkdir(exist_ok=True,parents=True)
    cache=output/"cache"
    cache.mkdir(exist_ok=True)
    if (output/"test_manifest_lock.json").is_file():
        raise SystemExit("Fold exports are already finalized; choose a new output directory for a rebuild")
    write_json(output/"channel_map.json",{"seasons":SEASONS,"features_per_season":[*BANDS,"NDVI"],
               "reflectance_divisor":SCALE,"ndvi_epsilon":EPS,"cache_ndvi_clip":[-1.0,1.0],"cloud_data_in_model_input":False})
    write_json(output/"view_config.json",{"seasons":SEASONS,"season_reference_month":9,
               "clean":"per-season pointwise median of 3 lowest proxy dates",
               "cloud":"per-season highest proxy within [0.20,0.60], otherwise highest of the season",
               "equal_proxy_draws":"earliest date, then smallest frame index",
               "missing_season":"zeros in both views","low_cloud_threshold":0.10,
               "label_mapping":LABEL_MAPPING,"cloud_proxy_sha256":sha(a.proxy)})
    client=boto3.client("s3",config=Config(connect_timeout=8,read_timeout=40,retries={"mode":"standard","max_attempts":8}))
    descriptor=client.head_object(Bucket=BUCKET,Key=KEY)
    assert descriptor["ContentLength"]==ARCHIVE_BYTES and descriptor["ETag"]==proxy_report["source_etag"]
    stats={f:np.zeros((3,44),dtype=np.float64) for f in range(1,6)}
    raw_counts={f:np.zeros(20,dtype=np.int64) for f in stats}
    mins=np.full(10,np.inf)
    maxs=np.full(10,-np.inf)
    entries=[]; cache_sums=[]; view_audit=[]; no_diff=0
    with zipfile.ZipFile(S3Seekable(client,ARCHIVE_BYTES,descriptor["ETag"])) as archive:
        images={}
        labels={}
        for info in archive.infolist():
            for pattern,table in ((PATH_PATTERN,images),(ANNOTATION,labels)):
                match=pattern.search(info.filename)
                if match and int(match.group(1)) in metadata:
                    pid=int(match.group(1))
                    assert pid not in table
                    table[pid]=info
        assert set(images)==set(labels)==set(metadata)
        # Read labels separately in archive order to avoid jumping back and forth across 28 GB.
        labels_by_id={}
        for pid,info in sorted(labels.items(),key=lambda pair:pair[1].header_offset):
            with archive.open(info) as file:
                raw=np.load(file,allow_pickle=False)
            semantic=raw[0] if raw.ndim==3 else raw
            assert semantic.shape==(128,128) and semantic.dtype.kind in "iu"
            assert int(semantic.min())>=0 and int(semantic.max())<=19
            source_fold=int(metadata[pid]["Fold"])
            raw_counts[source_fold]+=np.bincount(semantic.ravel(),minlength=20)
            labels_by_id[pid]=np.where(semantic==19,0,semantic).astype(np.uint8)
        for count,(pid,info) in enumerate(sorted(images.items(),key=lambda pair:pair[1].header_offset),1):
            with archive.open(info) as file:
                frames=np.load(file,allow_pickle=False)
            timeline=rows[pid]
            expected_dates={int(i):str(date) for i,date in metadata[pid]["dates-S2"].items()}
            assert frames.shape==(len(timeline),10,128,128) and frames.dtype==np.int16
            assert [x[0] for x in timeline]==list(range(len(timeline)))
            fold=int(metadata[pid]["Fold"])
            assert all(expected_dates[i]==date and f==fold for i,date,_,f in timeline)
            mins=np.minimum(mins,frames.min(axis=(0,2,3)))
            maxs=np.maximum(maxs,frames.max(axis=(0,2,3)))
            clean,cloud,present,cdates,ddates,ratio=stack_views(frames,timeline)
            clean16=clean.astype(np.float16)
            cloud16=cloud.astype(np.float16)
            assert np.isfinite(clean16).all() and np.isfinite(cloud16).all()
            if np.array_equal(clean16,cloud16):
                no_diff+=1
            effective=(present.repeat(11)*16384).astype(np.float64)
            c64=clean16.astype(np.float64).reshape(44,-1)
            stats[fold]+=np.stack((effective,c64.sum(axis=1),(c64*c64).sum(axis=1)))
            stored=cache/f"{pid}.npz"
            temp=stored.with_suffix(".tmp")
            with temp.open("wb") as file:
                np.savez(file,clean=clean16,cloud=cloud16,label=labels_by_id.pop(pid),fold=fold,patch_id=pid,
                         season_present=present,cloud_cover=ratio,clean_dates=cdates,cloud_dates=ddates)
            temp.replace(stored)
            entries.append(dict(patch_id=pid,fold=fold,cache_path=f"cache/{pid}.npz",
                                cloud_cover_proxy=f"{ratio:.12f}",low_cloud=int(ratio<.1),n_dates=len(timeline)))
            cache_sums.append(dict(patch_id=pid,sha256=sha(stored)))
            view_audit.append(dict(patch_id=pid,fold=fold,missing_seasons=int((~present).sum()),low_cloud=int(ratio<.1)))
            if count%100==0:
                print(f"Prepared {count}/{len(images)} patches",flush=True)
    entries.sort(key=lambda row:row["patch_id"])
    inventory=manifests(output,entries,stats)
    write_csv(output/"cache_sha256.csv",("patch_id","sha256"),sorted(cache_sums,key=lambda row:row["patch_id"]))
    write_csv(output/"audit_views.csv",("patch_id","fold","missing_seasons","low_cloud"),sorted(view_audit,key=lambda row:row["patch_id"]))
    proof=dict(status="data_ready_for_G0_review",patches=2433,official_fold_rotation=inventory,
               bands=dict(zip(BANDS,zip(mins.astype(int).tolist(),maxs.astype(int).tolist()))),
               nonfinite_count=0,raw_class_pixels_by_fold={f:c.tolist() for f,c in raw_counts.items()},
               label_mapping=LABEL_MAPPING,identical_views_retained=no_diff,low_cloud_retained=sum(e["low_cloud"] for e in entries),
               training_metric="validation_mIoU",proxy_sha256=sha(a.proxy),
               pastis_test_evaluated=False,forty_test_accessed=False)
    write_json(output/"stage0_audit.json",proof)
    names=sorted(p for p in output.iterdir() if p.suffix in {".json",".csv"})
    (output/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in names),encoding="utf8")
    print(json.dumps(proof,indent=2),flush=True)

if __name__=="__main__":
    main()

