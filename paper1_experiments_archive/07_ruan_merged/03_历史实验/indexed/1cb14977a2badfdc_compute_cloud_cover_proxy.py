"""Compute the frozen PASTIS S2 cloud-cover proxy from the existing archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import zipfile

import boto3
from botocore.config import Config
import numpy as np

BUCKET = "paper1-forty-20261125-7a4c"
KEY = "pastis/v72-staging-20261130/PASTIS.zip"
ARCHIVE_BYTES = 28760245504
META_SHA = "0a71d6bafbf63358341ac7daf6040ffb131483afcceec8e322877bbef873a2cd"
BLOCK_BYTES = 64 * 1024**2
PATH_PATTERN = re.compile(r"(?:^|/)DATA_S2/S2_(\d+)\.npy$")
SCALE = 10000.0
EPS = 1e-6
FIELDS = ("patch_id", "fold", "date", "frame_index", "cloud_pixels", "total_pixels", "cloud_cover_proxy")

class S3Seekable:
    def __init__(self, client, size, etag):
        self.client = client
        self.size = size
        self.etag = etag
        self.position = 0
        self.block_start = -BLOCK_BYTES
        self.block = b""

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, position, origin=0):
        new_position = (0, self.position, self.size)[origin] + position
        if new_position < 0:
            raise ValueError("Negative archive position")
        self.position = new_position
        return self.position

    def read(self, size=-1):
        left = self.size - self.position
        left = max(0, left if size < 0 else min(left, size))
        parts = []
        while left:
            if not self.block_start <= self.position < self.block_start + len(self.block):
                self.block_start = self.position // BLOCK_BYTES * BLOCK_BYTES
                end = min(self.block_start + BLOCK_BYTES, self.size)
                response = self.client.get_object(
                    Bucket=BUCKET, Key=KEY, IfMatch=self.etag,
                    Range=f"bytes={self.block_start}-{end - 1}",
                )
                with response["Body"] as body:
                    self.block = body.read()
                if len(self.block) != end - self.block_start:
                    raise IOError("Incomplete S3 archive range")
            offset = self.position - self.block_start
            chunk = self.block[offset:offset + left]
            parts.append(chunk)
            self.position += len(chunk)
            left -= len(chunk)
        return b"".join(parts)

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def cloud_mask(frame):
    blue = frame[0].astype(np.float32) / SCALE
    red = frame[2].astype(np.float32) / SCALE
    nir = frame[6].astype(np.float32) / SCALE
    ndvi = (nir - red) / (nir + red + EPS)
    return (blue > 0.20) & (ndvi < 0.15)

def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def visual_sample_ids(metadata):
    by_fold = {fold: sorted(pid for pid, row in metadata.items() if row["Fold"] == fold) for fold in range(1, 6)}
    return {pid for ids in by_fold.values() for pid in (ids[len(ids)//3], ids[2*len(ids)//3])}

def montage(samples, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(samples)//3, 6, figsize=(14, 2.1*(len(samples)//3)), squeeze=False)
    for i, (pid, date, fold, rgb, mask, coverage) in enumerate(sorted(samples, key=lambda x: (x[2], x[0], x[1]))):
        row, col = divmod(i, 3)
        rgb_ax, overlay_ax = axes[row, 2*col:2*col+2]
        rgb_ax.imshow(rgb)
        overlay = rgb.copy()
        overlay[mask] = .42*overlay[mask] + .58*np.array([0.99, 0.19, 0.08])
        overlay_ax.imshow(overlay)
        rgb_ax.set_title(f"Fold {fold} | {pid} | {date}", fontsize=8)
        overlay_ax.set_title(f"Proxy {coverage:.1%}", fontsize=8)
        for ax in (rgb_ax, overlay_ax):
            ax.set_axis_off()
    fig.tight_layout(pad=.6)
    fig.savefig(output, dpi=125, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert sha(args.metadata)==META_SHA
    metadata={}
    for feature in json.loads(args.metadata.read_text())["features"]:
        row=feature["properties"]
        pid=int(row["ID_PATCH"])
        assert pid not in metadata
        row["Fold"]=int(row["Fold"])
        metadata[pid]=row
    folds=Counter(row["Fold"] for row in metadata.values())
    assert len(metadata)==2433 and set(folds)=={1,2,3,4,5}
    client=boto3.client("s3",config=Config(connect_timeout=8,read_timeout=40,retries={"mode":"standard","max_attempts":8}))
    descriptor=client.head_object(Bucket=BUCKET,Key=KEY)
    assert descriptor["ContentLength"]==ARCHIVE_BYTES
    args.output.mkdir(exist_ok=True,parents=True)
    targets=visual_sample_ids(metadata)
    visuals=[]
    rows=[]
    with zipfile.ZipFile(S3Seekable(client,ARCHIVE_BYTES,descriptor["ETag"])) as archive:
        members={}
        for info in archive.infolist():
            match=PATH_PATTERN.search(info.filename)
            if match and int(match.group(1)) in metadata:
                pid=int(match.group(1))
                assert pid not in members
                members[pid]=info
        assert set(members)==set(metadata), sorted(set(metadata)-set(members))[:10]
        for done, (pid, info) in enumerate(sorted(members.items(),key=lambda item:item[1].header_offset),1):
            with archive.open(info) as file:
                stack=np.load(file,allow_pickle=False)
            dates=sorted(((int(index),str(date)) for index,date in metadata[pid]["dates-S2"].items()))
            assert stack.ndim==4 and stack.shape[1:]==(10,128,128) and stack.dtype==np.int16
            assert [i for i,_ in dates]==list(range(stack.shape[0])), (pid,stack.shape,len(dates))
            assert all(re.fullmatch("[0-9]{8}",d) for _,d in dates)
            indexes={0,len(dates)//2,len(dates)-1} if pid in targets else set()
            for frame_index,date in dates:
                frame=stack[frame_index]
                mask=cloud_mask(frame)
                cloud_pixels=int(np.count_nonzero(mask))
                ratio=cloud_pixels/mask.size
                rows.append(dict(patch_id=pid,fold=metadata[pid]["Fold"],date=date,frame_index=frame_index,
                                 cloud_pixels=cloud_pixels,total_pixels=mask.size,cloud_cover_proxy=f"{ratio:.12f}"))
                if frame_index in indexes:
                    rgb=np.clip(np.moveaxis(frame[[2,1,0]],0,-1).astype(np.float32)/(SCALE*0.35),0,1)**0.8
                    visuals.append((pid,date,metadata[pid]["Fold"],rgb,mask,ratio))
            if done%100==0:
                print(f"Processed {done}/{len(metadata)} patches, {len(rows)} frames",flush=True)

    assert len(rows)==sum(len(row["dates-S2"]) for row in metadata.values())
    assert len({(row["patch_id"],row["frame_index"]) for row in rows})==len(rows)
    assert len(visuals)==30
    csv_path=args.output/"cloud_cover_proxy.csv"
    temporary=csv_path.with_suffix(".tmp")
    write_csv(temporary,FIELDS,sorted(rows,key=lambda row:(row["patch_id"],row["frame_index"])))
    temporary.replace(csv_path)
    montage(visuals,args.output/"cloud_cover_proxy_qc.png")
    ratios=np.array([float(row["cloud_cover_proxy"]) for row in rows])
    receipt=dict(method="spectral_cloud_cover_proxy",patches=len(metadata),frames=len(rows),fold_patch_counts=dict(sorted(folds.items())),
                 source_uri=f"s3://{BUCKET}/{KEY}",source_etag=descriptor["ETag"],source_metadata_sha256=META_SHA,
                 band_indices_zero_based=dict(B02=0,B04=2,B08=6),reflectance_divisor=SCALE,
                 criteria={"B02_gt":0.20,"NDVI_lt":0.15,"NDVI_formula":"(B08-B04)/(B08+B04+1e-6)"},
                 denominator="all 128x128 pixels in each frame",
                 quantiles=dict(zip(("min","p10","p50","p90","max"),np.quantile(ratios,[0,.1,.5,.9,1]).tolist())),
                 qc_frames=len(visuals),usage="date selection only",used_as_model_input=False,
                 pastis_test_evaluated=False,forty_official_test_accessed=False,
                 script_sha256=sha(Path(__file__)),csv_sha256=sha(csv_path))
    (args.output/"cloud_cover_proxy_audit.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=="__main__":
    main()

