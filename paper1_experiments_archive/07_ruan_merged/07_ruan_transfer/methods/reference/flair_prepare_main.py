"""Join the frozen FLAIR-HUB release at ROI and acquisition date resolution."""
import csv
import io
import json
import sqlite3
import struct
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ARCHIVES = Path("archives")
METADATA = Path("metadata")
MODES = ("AERIAL_LABEL-COSIA","SENTINEL2_MSK-SC","SENTINEL2_TS")

def satellite(data,channels):
    endian={b"II":"<",b"MM":">"}[data[:2]]
    assert struct.unpack_from(endian+"H",data,2)[0]==42
    base=struct.unpack_from(endian+"I",data,4)[0]
    n=struct.unpack_from(endian+"H",data,base)[0]
    tags={}
    for i in range(n):
        off=base+2+12*i
        tag,kind,count,value=struct.unpack_from(endian+"HHII",data,off)
        tags[tag]=(kind,count,value,off)
    def single(tag):
        kind,count,value,off=tags[tag]
        assert count==1
        return struct.unpack_from(endian+{3:"H",4:"I"}[kind],data,off+8)[0]
    width,height,bands=map(single,(256,257,277))
    assert width==height==10 and bands%channels==0
    if single(259)==1 and single(284)==1 and single(278)>=height and tags[273][1]==1:
        offset,length=single(273),single(279)
        assert length==width*height*bands*2
        values=np.frombuffer(data,dtype=endian+"u2",count=length//2,offset=offset)
    else:
        import tifffile
        with tifffile.TiffFile(io.BytesIO(data)) as instrument:
            page=instrument.pages[0]
            pixels=page.asarray()
            if page.axes=="SYX":
                pixels=pixels.transpose(1,2,0)
            assert pixels.shape==(height,width,bands),(page.axes,pixels.shape,bands)
        values=pixels
    return values.reshape(height,width,-1,channels).transpose(2,3,0,1)

def annotation(data):
    with Image.open(io.BytesIO(data)) as image:
        src=np.asarray(image)
    assert src.shape==(512,512)
    steps=np.rint(np.linspace(0,512,11)).astype(int)[:-1]
    def reduce(mask):
        return np.add.reduceat(np.add.reduceat(mask.astype(np.int32),steps,0),steps,1)
    tree=reduce(np.isin(src,[12,13]))
    other=reduce((src>=0)&(src<=11))
    all_pixels=reduce(np.ones_like(src))
    output=np.full((10,10),-100,dtype=np.int8)
    output[(tree>=.75*all_pixels)]=1
    output[(other>=.75*all_pixels)]=0
    return output

def metadata_rows(file,columns):
    name=file.removesuffix(".gpkg")
    with sqlite3.connect(METADATA/file) as db:
        return dict((r[0],r[1:]) for r in db.execute(f'SELECT {columns} FROM "{name}"'))

def get_metadata():
    geo=metadata_rows("GLOBAL_ALL_MTD_GEOM.gpkg","patch_id, ROI_id, patch_row, patch_col, ROI_nbpatchy, ROI_nbpatchx")
    split=metadata_rows("GLOBAL_ALL_MTD_SPLIT.gpkg","patch_id, split_1")
    times=metadata_rows("GLOBAL_SENTINEL2_MTD_DATES.gpkg","patch_id, acquisition_dates")
    return geo,split,times

def archive_index(z,kind):
    return {Path(x).stem.replace("_"+kind,""):x for x in z.namelist() if x.endswith(".tif")}

def stage_roi(roi,keys,indexes,archives,meta,path):
    geo,split,dtime=meta
    splits={split[k][0] for k in keys}
    if len(splits)!=1: return None
    partition=splits.pop()
    h,w=map(int,geo[keys[0]][3:5])
    y=np.full((10*h,10*w),-100,dtype=np.int8)
    pictures={}
    clouds={}
    snows={}
    for k in keys:
        rr,cc=map(int,geo[k][1:3])
        region=np.s_[(rr-1)*10:rr*10,(cc-1)*10:cc*10]
        y[region]=annotation(archives[0].read(indexes[0][k]))
        dates=json.loads(dtime[k][0])
        ms=satellite(archives[1].read(indexes[1][k]),2)
        ts=satellite(archives[2].read(indexes[2][k]),10)
        assert len(dates)==len(ms)==len(ts),(k,len(dates),len(ms),len(ts))
        for index in range(len(ts)):
            date=dates[str(index+1)]
            if date not in pictures:
                pictures[date]=np.zeros((10,*y.shape),dtype=np.uint16)
                clouds[date]=np.full(y.shape,255,dtype=np.uint8)
                snows[date]=np.full(y.shape,255,dtype=np.uint8)
            pictures[date][:,region[0],region[1]]=ts[index]
            snows[date][region]=np.minimum(ms[index,0],255).astype(np.uint8)
            clouds[date][region]=np.minimum(ms[index,1],255).astype(np.uint8)
    if (y==0).sum()<25 or (y==1).sum()<25: return None
    result=[]
    for date in sorted(pictures):
        valid=(y>=0)&(pictures[date]!=0).any(axis=0)&(clouds[date]<=100)&(snows[date]<20)
        if valid.sum()<.65*(y>=0).sum(): continue
        cv=valid&(clouds[date]>=60)
        frac=float(cv.sum()/valid.sum())
        cls="clear" if frac<.05 else "cloud"
        result.append((roi,partition,date,cls,int(valid.sum()),int((valid&(y==1)).sum()),int((cv&(y==1)).sum()),frac))
    if not result: return None
    keep=[r[2] for r in result]
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,labels=y,dates=np.asarray(keep),partition=partition,
                            x=np.stack([pictures[d] for d in keep]),cloud=np.stack([clouds[d] for d in keep]),
                            snow=np.stack([snows[d] for d in keep]))
    tmp.replace(path)
    return result

FIELDS=("roi","partition","date","view","valid_px","forest_px","cloud_forest_px","cloud_fraction")

def process(domain,meta,dest):
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/f"{domain}_observations.csv"
    if path.exists(): return
    with (ZipFile(ARCHIVES/f"{domain}_{MODES[0]}.zip") as a,
          ZipFile(ARCHIVES/f"{domain}_{MODES[1]}.zip") as b,
          ZipFile(ARCHIVES/f"{domain}_{MODES[2]}.zip") as c):
        archives=(a,b,c)
        indices=[archive_index(z,kind) for z,kind in zip(archives,MODES)]
        keys=set.intersection(*(set(i) for i in indices))
        groups=defaultdict(list)
        for k in sorted(keys):
            groups[meta[0][k][0]].append(k)
        tmp=path.with_suffix(".tmp")
        count=0
        with tmp.open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(FIELDS)
            for roi,patches in sorted(groups.items()):
                try:
                    results=stage_roi(roi,patches,indices,archives,meta,dest/f"{roi}.npz")
                except Exception as error:
                    raise RuntimeError(f"Failed to prepare {domain}/{roi}") from error
                if results:
                    writer.writerows(results)
                    count+=len(results)
        tmp.replace(path)
        print("OBSERVATIONS_READY",domain,"ROI_candidates",len(groups),"observations",count,flush=True)

if __name__=="__main__":
    import sys,time
    side=int(sys.argv[1])
    with open("official_inventory.csv",encoding="utf-8-sig") as f:
        domains=sorted({r["domain_year"] for r in csv.DictReader(f)})[side-1::2]
    meta=get_metadata()
    for domain in domains:
        while not all((ARCHIVES/f"{domain}_{mode}.zip").exists() for mode in MODES):
            time.sleep(5)
        process(domain,meta,Path("prepared"))
    print("ALL_ASSIGNED_DOMAINS_PREPARED",flush=True)
