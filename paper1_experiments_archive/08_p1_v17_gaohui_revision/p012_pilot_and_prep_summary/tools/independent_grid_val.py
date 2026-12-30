"""Locked independent grid validation. No segmentation scores, models or label access."""
import argparse, csv, datetime as dt, gzip, hashlib, io, json, math, os, re, sys, time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent if HERE.name=="tools" else HERE
MAN=BASE/"independent_grid_val_manifest.csv"
META_SHA="a6ca96168078302ce8c1ff4ac65f9942fbe4f09e47b61cfcb143df7cf87d930c"
LOCK="8c61a4dde4edb9f5dfdd8b31b8cfeb3b0547b5cbef8c069bd728e82086248968"
SEED="ForTy-IV100-20261230-v1"
HYP=("H4b","H1_round")
NODES=("va","seoul")
def check(x,msg):
    if not x:raise ValueError(msg)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def js(x):
    return json.dumps(x,sort_keys=True,default=lambda v:v.tolist(),allow_nan=False).encode()
def csvdata(a):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in a for k in r)),lineterminator="\n")
    w.writeheader();w.writerows(a)
    return f.getvalue().encode()
def put(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".part")
    with tmp.open("wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def sample():
    p=BASE/"test_20148_metadata.csv"
    check(sha(p)==META_SHA,"metadata drift")
    raw=read(p)
    check(len(raw)==len({r["patch_id"] for r in raw})==20148,"metadata")
    pool=defaultdict(list);blocks=set();shards=set()
    for r in raw:
        lat,lon=float(r["lat"]),float(r["lon"])
        zone=min(60,int((lon+180)//6)+1)
        block=f"{math.floor(lat)}:{math.floor(lon)}"
        if int(r["shard"])==109:
            blocks.add(block)
            continue
        check(int(r["utm_epsg"])==(32600 if lat>=0 else 32700)+zone,"UTM metadata")
        hemi="N" if lat>=0 else "S"
        edge=min((lon+180)%6,6-(lon+180)%6)*111.32*math.cos(math.radians(lat))
        node=NODES[int(int(r["shard"])>=512)]
        band=int(abs(lat)//15)*15
        digest=hashlib.sha256((SEED+"|"+r["patch_id"]).encode()).hexdigest()
        pool[node,hemi,band].append(dict(node=node,hemisphere=hemi,abs_lat_lower=band,
            boundary_km=round(edge,5),degree_id=block,primary="H4b" if hemi=="N" else "H1_round",
            order_sha256=digest,**{k:r[k] for k in ("patch_id","shard","record_idx","lat","lon","utm_epsg")}))
    out=[]
    for node in NODES:
        for hemi,quotas in (("N",[5]*5+[1]),("S",[6]*4)):
            for j,n in reversed(list(enumerate(quotas))):
                a=sorted(pool[node,hemi,j*15],key=lambda r:r["order_sha256"])
                for i in range(n):
                    wanted="near" if i<n//2 else "interior"
                    free=[r for r in a if r["degree_id"] not in blocks and r["shard"] not in shards]
                    # Very high latitudes: if the specified edge stratum is empty use a deterministic fallback.
                    check(free,"stratum exhausted")
                    v=next((r for r in free if (r["boundary_km"]<=12 if wanted=="near" else r["boundary_km"]>=30)),free[0])
                    out.append(dict(v,requested=wanted,rank=len(out)+1))
                    blocks.add(v["degree_id"]);shards.add(v["shard"])
    check(len(shards)==len(out)==100 and len(blocks)==137,"independence")
    return out
def locked():
    check(sha(MAN)==LOCK,"manifest drift")
    a=read(MAN)
    check(len(a)==len(set(r["degree_id"] for r in a))==100 and all(int(r["shard"])!=109 for r in a),"split")
    return a

sys.path.insert(0,str(BASE.parent/"p012_pilot_00109"/"src") if HERE.name=="tools" else str(HERE))
import a16_io as io16
import a16_grid_h4 as gh
import record_io
BROOT=Path("/opt/dlami/nvme/p012_stageB_prep")
SEAS=("DJF","MAM","JJA","SON")
BANDS=dict(B2="B02",B3="B03",B4="B04",B8="B08",SCL="SCL")
def offsets():
    orig=next(BASE.parents[2].glob("*/*/P1_Ruan_Merged/03_*/indexed/d2424f23b4b79a92_test_20148_manifest.csv"))
    check(sha(orig)=="d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44","index")
    subset={r["patch_id"]:r for r in locked()}
    found={}
    for r in read(orig):
        pid=r["sample_id"]
        if pid in subset:
            x=subset[pid]
            check(r["index_in_shard"]==x["record_idx"] and r["source_shard"].endswith("-%05d-of-01024"%int(x["shard"])),"offset key")
            found[pid]=int(r["byte_offset"])
    check(len(found)==100,"offsets")
    return found
def decode(f,point):
    check(len(f)>=16 and record_io.masked_crc(f[:8])==int.from_bytes(f[8:12],"little"),"header crc")
    n=int.from_bytes(f[:8],"little")
    pay=f[12:12+n]
    check(n<=len(f)-16 and record_io.masked_crc(pay)==int.from_bytes(f[12+n:16+n],"little"),"payload crc")
    msg=record_io.example_type()()
    msg.ParseFromString(pay);features=msg.features.feature
    check(list(features["id"].int64_list.value)==[int(point["patch_id"])],"id")
    for k in ("lat","lon"):
        check(np.float32(features[k].float_list.value[0])==np.float32(point[k]),"coords")
    shape=(4,128,128,10)
    x=np.asarray(features["s2"].float_list.value,np.float32).reshape(shape)
    o=np.asarray(features["s2_mask"].int64_list.value,np.int64).reshape(shape)
    check(np.isin(o,[0,1]).all(),"mask")
    o=o.astype(bool)&np.isfinite(x)
    return np.where(o,np.clip(x/np.float32(10000),0,1),0)[...,[0,1,2,6]],o[...,[0,1,2,6]]
def ref(point,start):
    import requests
    url="https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/forty_v1-test.tfrecord-%05d-of-01024"%int(point["shard"])
    for retry in range(5):
        try:
            with requests.get(url,headers={"Range":f"bytes={start}-{start+8388607}","Accept-Encoding":"identity"},
                              timeout=(10,50),stream=True) as res:
                check(res.status_code==206 and res.headers.get("Content-Range","").startswith(f"bytes {start}-"),"GCS Range")
                return decode(res.content,point)
        except Exception:
            if retry==4:raise
            time.sleep(2**retry)

def catalog(point,folder):
    p=folder/("shard_%05d"%int(point["shard"]))
    meta=json.loads(p.with_suffix(".meta.json").read_bytes())
    data=p.with_suffix(".jsonl.gz")
    check(meta["jsonl_gz_sha256"]==sha(data) and meta["query_stats"]["failures"]==0,"STAC incomplete")
    out=[]
    with gzip.open(data) as f:
        for line in f:
            r=json.loads(line)
            if str(r["patch_id"])==point["patch_id"] and r["datetime"].startswith("2020-"):out.append(r)
    return out
def season(date):return SEAS[date.month%12//3]
def ordered(items):
    days=defaultdict(list)
    for r in items:
        t=dt.date.fromisoformat(r["datetime"][:10])
        days[t].append(r)
    def sort(t):
        return abs((t-dt.date(2020+(t.month==12),1+3*SEAS.index(season(t)),15)).days),t
    ds=sorted(days,key=sort)
    # Round-robin by seasonal anchor distance within each season.
    groups={s:[t for t in ds if season(t)==s] for s in SEAS}
    for j in range(max(map(len,groups.values()),default=0)):
        for t in sorted([v[j] for v in groups.values() if len(v)>j],key=sort):
            yield t,days[t]
def candidate(raw,p):
    assets={}
    meta=raw["raster_scale_offset_nodata"]
    for name,k in BANDS.items():
        href=raw["scl_href"] if k=="SCL" else raw["band_hrefs"].get(k)
        if not href:return None
        scale,offset,nd=meta["per_band"][k] if not meta["uniform"] else (meta["scale"],meta["offset"],meta["nodata"])
        assets[io16.BANDS[name]]=dict(href=href,raster_bands=[dict(scale=scale,offset=offset,nodata=nd)])
    return dict(patch_id=p["patch_id"],item_id=raw["item_id"],assets=assets,
                processing_baseline=raw["processing_baseline"],date=raw["datetime"],platform=raw["platform"],
                orbit=raw["relative_orbit"],tile=raw["mgrs_tile"])
def passes(items,p):
    by=defaultdict(list)
    for r in items:
        c=candidate(r,p)
        if c:by[c["platform"],c["orbit"]].append(c)
    for k in sorted(by,key=str):
        vv=by[k]
        pb=max(c["processing_baseline"] for c in vv)
        yield sorted([c for c in vv if c["processing_baseline"]==pb],key=lambda c:(c["tile"],c["item_id"]))

def grid_of(p):
    from pyproj import Transformer
    e,n=Transformer.from_crs(4326,int(p["utm_epsg"]),always_xy=True).transform(float(p["lon"]),float(p["lat"]),errcheck=True)
    return dict(crs="EPSG:"+p["utm_epsg"],center_easting=e,center_northing=n,lat=float(p["lat"]),lon=float(p["lon"]))
def diagnose(data,x,o):
    ans={}
    for name,(y,clear) in data.items():
        z=gh.measure(x,y,o,clear)
        ans[name]={k:(v.item() if isinstance(v,np.generic) else v) for k,v in z.items()}
    return ans
def decision(p,records):
    row=dict(patch_id=p["patch_id"],node=p["node"],hemi=p["hemisphere"],primary=p["primary"],
             dates=len(records),cross=any(z["cross"] for z in records))
    for h in HYP:
        vals=[r["result"][h] for r in records if r["result"][h]["reliable"]][:2]
        xy=np.array([[v["dx"],v["dy"]] for v in vals])
        row[h+"_n"]=len(vals)
        row[h+"_daily"]=len(vals)==2 and gh.within(xy)
        for i,k in enumerate(["dx","dy"]):
            row[h+"_"+k]=float(np.median(xy[:,i])) if len(vals)==2 else None
        row[h+"_median"]=len(vals)==2 and gh.within(np.median(xy,axis=0))
    return row

def validate(p,meter,out):
    pid=p["patch_id"];g=grid_of(p)
    io16.grid=lambda c:g
    trs=gh.transforms(g)
    folder=BROOT/"stac"
    items=catalog(p,folder)
    check(items,"no STAC candidates; verify B0-2 first")
    x,o=ref(p,json.loads((BASE/"offsets.json").read_bytes())[pid])
    notes=[];records=[]
    for day,raw in ordered(items):
        options=[]
        for group in passes(raw,p):
            candidates=[]
            for c in group:
                src=io16.source(meter,c,"SCL",128,"iv_scl",pid,24)
                if src is None:continue
                s,v=io16.warp(src,g,trs["H0"])
                valid=v&(s>=2)&(s<=11)
                candidates.append((c,src,s,valid))
                if valid.all():break
            if not candidates:continue
            best=min(candidates,key=lambda z:(-int(z[3].sum()),z[0]["tile"],z[0]["item_id"]))
            options.append(best)
        if not options:
            notes.append(dict(day=day.isoformat(),reason="no_complete_asset"))
            continue
        c,src,s,v=min(options,key=lambda z:(-int(z[3].sum()),z[0]["date"],z[0]["item_id"]))
        den=int(v.sum());num=int(np.isin(s,[3,8,9,10]).sum())
        notes.append(dict(day=day.isoformat(),item=c["item_id"],num=num,den=den))
        if den*100<95*16384 or num*100>=5*den:continue
        sources={"SCL":src}
        for k in gh.CH:sources[k]=io16.source(meter,c,k,128,"iv_control",pid,24)
        check(all(v is not None for v in sources.values()),"source missing")
        i=SEAS.index(season(day));buf=dict(s0=x[i],obs=o[i]);data={}
        for h in HYP:
            bands=[io16.warp(sources[k],g,trs[h]) for k in gh.CH]
            scl,valid=io16.warp(src,g,trs[h])
            clear=np.isin(scl,[4,5,6])&valid&np.logical_and.reduce([q[1] for q in bands])
            y=np.clip(np.stack([q[0] for q in bands],2),0,1)
            data[h]=y,clear
            buf[h+"_rho4"]=y;buf[h+"_clear"]=clear
        ans=diagnose(data,x[i],o[i])
        stem=f"{pid}_{day.isoformat()}.npz"
        arr=io.BytesIO()
        np.savez_compressed(arr,**buf,**{k:v[0] for k,v in sources.items()},
                            meta=np.asarray(js({k:v[1] for k,v in sources.items()}).decode()))
        put(out/stem,arr.getvalue())
        records.append(dict(item=c["item_id"],date=day.isoformat(),grid=g,affines=trs,result=ans,
                     cross=int(c["item_id"].split("_")[1][1:3])!=int(p["utm_epsg"])%100,
                     file=stem,sha256=sha(out/stem)))
        # Fixed two original dates, then supplement only weak peaks. No offset-based retries.
        if len(records)==6 or all(sum(v["result"][h]["reliable"] for v in records)>=2 for h in HYP):break
    return dict(point=p,scans=notes,controls=records,summary=decision(p,records))

def codehash():
    return hashlib.sha256("".join(sha(p) for p in (Path(__file__),Path(gh.__file__),Path(io16.__file__),Path(record_io.__file__))).encode()).hexdigest()
def ship(p,out,doc):
    import tarfile
    fn=out/"packets"/(p["patch_id"]+".tar.gz")
    fn.parent.mkdir(exist_ok=True,parents=True)
    tmp=fn.with_suffix(".part")
    with tarfile.open(tmp,"w:gz",compresslevel=2) as t:
        blob=js(doc);head=tarfile.TarInfo("result.json");head.size=len(blob)
        t.addfile(head,io.BytesIO(blob))
        for r in doc["controls"]:t.add(out/r["file"],arcname=r["file"])
    os.replace(tmp,fn)
    put(fn.with_suffix(".ready"),(sha(fn)+"\n").encode())
def run(node):
    import fcntl,shutil
    check(BASE.parent==BROOT and BASE.name.startswith("iv100_") and BASE.resolve()==BASE,"isolation")
    start=0 if node=="va" else 512
    receipt=BROOT/"state"/f"stac_done_{start:05d}_{start+511:05d}.json"
    if receipt.exists():
        check(json.loads(receipt.read_bytes())["done"]==512,"B0-2 not complete")
    check(all((BROOT/"stac"/f"shard_{k:05d}.meta.json").is_file() for k in range(start,start+512)),
          "B0-2 node not complete")
    out=BASE/node;out.mkdir(exist_ok=True)
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def guard():
        hb=BASE/"state/heartbeat.json"
        check(not (BASE/"state/STOP.json").exists() and hb.exists() and time.time()-hb.stat().st_mtime<20,
              "Spot notice/heartbeat")
        check(shutil.disk_usage(out).free>30*2**30,"disk reserve")
    def event(d):
        with (out/"requests.jsonl").open("ab") as f:f.write(js(dict(d,epoch=time.time()))+b"\n")
    io16.guard=guard;io16.event=event
    data=[p for p in locked() if p["node"]==node]
    version=codehash()
    check(len(data)==50,"node quota")
    fail=[]
    with io16.Meter() as meter:
        for p in data:
            guard()
            pid=p["patch_id"]
            result=out/(pid+".json")
            if result.exists():
                z=json.loads(result.read_bytes())
                check(z["code"]==version and z["point"]==p,"resume drift")
                if not (out/"packets"/(pid+".tar.ready")).exists():ship(p,out,z)
                continue
            start=time.monotonic()
            try:
                doc=validate(p,meter,out)
                doc.update(code=version,lock=LOCK,elapsed=time.monotonic()-start,
                    stac_sha256=sha(BROOT/"stac"/("shard_%05d.jsonl.gz"%int(p["shard"]))))
                put(result,js(doc));ship(p,out,doc)
                print(pid,"done",len(doc["controls"]),flush=True)
            except Exception as e:
                fail.append(pid)
                print(pid,"PENDING",type(e).__name__,str(e)[:100] if isinstance(e,ValueError) else "",flush=True)
                guard()
                if len(fail)>=3:break
    check(not fail,"Retry same locked points: "+str(fail))
    put(out/"COMPLETE",version.encode())
def collect(folder):
    import tarfile
    pts=[]
    for p in locked():
        file=folder/p["node"]/(p["patch_id"]+".tar.gz")
        check(sha(file)==file.with_suffix(".ready").read_text().strip(),"package checksum")
        with tarfile.open(file,"r:gz") as tar:
            d=json.load(tar.extractfile("result.json"))
            check(d["point"]==p and d["lock"]==LOCK and d["code"]==codehash(),"point drift")
            for c in d["controls"]:
                blob=tar.extractfile(c["file"]).read()
                check(hashlib.sha256(blob).hexdigest()==c["sha256"],"window hash")
                with np.load(io.BytesIO(blob),allow_pickle=False) as z:
                    alt=diagnose({h:(z[h+"_rho4"],z[h+"_clear"]) for h in HYP},z["s0"],z["obs"])
                    for h in HYP:
                        for k in ["dx","dy","reliable","passes"]:
                            check(alt[h][k]==c["result"][h][k],"local phase mismatch")
            pts.append(decision(p,d["controls"]))
    tables,ok=aggregate(pts)
    put(folder/"points.csv",csvdata(pts));put(folder/"grid_stats.csv",csvdata(tables))
    put(folder/"verdict.json",js(dict(grid_gate_pass=ok,manifest=LOCK,code=codehash(),n=100,
             caution="Grid gate only. No segmentation or automatic Stage B release.")))
    print("GRID_GATE_PASS" if ok else "NO_GO",folder)
def aggregate(pts):
    tables=[]
    scopes={"all":pts,"north":[p for p in pts if p["hemi"]=="N"],
            "south":[p for p in pts if p["hemi"]=="S"],"cross":[p for p in pts if p["cross"]]}
    for a in (0,15,30,45,60,75):
        ids={r["patch_id"] for r in locked() if int(r["abs_lat_lower"])==a}
        scopes["abs_lat_"+str(a)]=[p for p in pts if p["patch_id"] in ids]
    for policy in ("hemisphere",*HYP):
        for name,rr in scopes.items():
            def field(p,k):return p[(policy if policy in HYP else p["primary"])+"_"+k]
            valid=[p for p in rr if field(p,"n")==2]
            row=dict(policy=policy,scope=name,n=len(rr),reliable=len(valid),
                     daily=sum(field(p,"daily") for p in rr),median=sum(field(p,"median") for p in rr))
            row["rate"]=row["daily"]/len(rr) if rr else 0
            for k in ("dx","dy"):
                v=[field(p,k) for p in valid]
                row[k]=float(np.median(v)) if v else None
                row[k+"_abs_p95"]=float(np.percentile(np.abs(v),95)) if v else None
            row["pass"]=bool(valid and row["rate"]>=.95 and max(abs(row["dx"]),abs(row["dy"]))<=.1+1e-9)
            tables.append(row)
    ok=len(pts)==100 and len(scopes["cross"])>=7 and all(r["pass"] for r in tables[:4])
    return tables,ok

def bundle(dst):
    import tarfile
    check(csvdata(sample())==MAN.read_bytes(),"regenerate mismatch")
    d=offsets()
    source=BASE.parent/"p012_pilot_00109"/"src"
    files={p.name:p for p in [Path(__file__),HERE/"run_grid.sh",MAN,*[source/n for n in ("record_io.py","a16_grid_h4.py","a16_io.py","a16_engineering.py","spot_watch.py")]]}
    with tarfile.open(dst,"x:gz") as t:
        for name,p in files.items():t.add(p,arcname=name)
        blob=js(d);head=tarfile.TarInfo("offsets.json");head.size=len(blob);t.addfile(head,io.BytesIO(blob))
    print(sha(dst))
def test():
    a=locked()
    check(csvdata(sample())==MAN.read_bytes() and len(offsets())==100,"sample reproducibility")
    check(Counter(p["node"] for p in a)==dict(va=50,seoul=50),"split")
    testcase=[dict(cross=True,result={h:dict(reliable=True,dx=0,dy=.5) for h in HYP})]*2
    pts=[decision(p,testcase) for p in a]
    check(not aggregate(pts)[1],"signed gate")
    for p in pts:
        for h in HYP:p[h+"_dy"]=0
    check(aggregate(pts)[1],"gate")
    for p in pts[:6]:p[p["primary"]+"_daily"]=False
    check(not aggregate(pts)[1],"denominator")
    s0=next((BASE.parent/"p012_pilot_00109"/"runs").glob("a1_00109*/restored/runs/*/work/s0/28420.npz"))
    with np.load(s0) as z:
        m=record_io.example_type()()
        for k,v,ty in (("id",[28420],"int64_list"),("lat",z["lat"],"float_list"),("lon",z["lon"],"float_list"),
                       ("s2",z["raw_dn"],"float_list"),("s2_mask",z["O"].astype(int),"int64_list")):
            getattr(m.features.feature[k],ty).value.extend(np.asarray(v).ravel().tolist())
        blob=m.SerializeToString();head=len(blob).to_bytes(8,"little")
        wire=head+record_io.masked_crc(head).to_bytes(4,"little")+blob+record_io.masked_crc(blob).to_bytes(4,"little")
        x,o=decode(wire,dict(patch_id=28420,lat=z["lat"],lon=z["lon"]))
        check(np.array_equal(x,z["rho"][...,[0,1,2,6]]) and np.array_equal(o,z["O"][...,[0,1,2,6]]),"decode")
    n=0;ex=0
    for p in a:
        if (BASE/"stac"/("shard_%05d.meta.json"%int(p["shard"]))).exists():
            items=catalog(p,BASE/"stac")
            check(items and any(list(passes(v,p)) for _,v in ordered(items)),"catalog")
            n+=1
            ex+=int(any(t["mgrs_tile"][:2]!=p["utm_epsg"][-2:] for t in items))
    w=next((BASE.parent/"p012_pilot_00109"/"runs").glob("a16_00109*/restored/runs/*/work"))
    controls=json.loads((w/"grid_h4_control_windows_manifest.json").read_bytes())
    evidence={(i["item_id"],i["hypothesis"]):i for i in read(w/"grid_h4_observations.csv")}
    for c in controls:
        file=w/c["file"]
        check(sha(file)==c["sha256"],"control hash")
        with np.load(file) as z:
            stats=diagnose({h:(z[h+"_rho4"],z[h+"_clear"]) for h in HYP},z["s0_rho4"],z["s0_obs4"])
            for h,v in stats.items():
                prior=evidence[c["item_id"],h]
                check(str(v["reliable"])==prior["reliable"],"PSR")
                if v["reliable"]:
                    check(v["dx"]==float(prior["dx"]) and v["dy"]==float(prior["dy"]),"peak drift")
    print("PASS",LOCK,"cached",n,"adjacent zone candidates",ex,"A16 controls",len(controls))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest",action="store_true")
    g.add_argument("--bundle",type=Path)
    g.add_argument("--run",choices=NODES)
    g.add_argument("--collect",type=Path)
    g.add_argument("--lock",action="store_true")
    opt=ap.parse_args()
    if opt.selftest:test()
    elif opt.bundle:bundle(opt.bundle)
    elif opt.run:run(opt.run)
    elif opt.collect:collect(opt.collect)
    elif opt.lock:
        data=csvdata(sample())
        check(hashlib.sha256(data).hexdigest()==LOCK,"sample changed")
        if not MAN.exists():put(MAN,data)
        locked()
