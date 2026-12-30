"""Selection and raw source-window geometry. Never load labels or model outputs here."""
from a2_core import *
from concurrent.futures import ThreadPoolExecutor
import re,gzip,threading
from contextlib import ExitStack

INDEX=B/"stac/shard_00109.jsonl.gz"
BKEY=dict(zip(aio.TEN,("B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12")))
OTHER=[k for k in aio.TEN if k not in aio.RGB]

def enrich(items,initial,cache):
    import requests
    check(not LOCAL,"no local network")
    # B0 compact records omit the product start. Never use the tile datetime as a substitute.
    uris=dict(initial)
    if cache.exists():uris.update(load(cache))
    needed=sorted(set(r["item_id"] for r in items)-uris.keys())
    session=requests.Session()
    session.trust_env=False
    def fetch(ids):
        for attempt in range(5):
            aio.guard()
            try:
                with session.post("https://earth-search.aws.element84.com/v1/search",
                     json=dict(collections=["sentinel-2-c1-l2a"],ids=ids,limit=len(ids)),timeout=(8,45)) as res:
                    res.raise_for_status()
                    for f in res.json()["features"]:
                        p=f["properties"]
                        if f["id"] in ids:
                            check(p.get("earthsearch:boa_offset_applied") is not True,"unexpected offset")
                            uris[f["id"]]=p["s2:product_uri"]
                    break
            except (requests.RequestException,KeyError):
                if attempt==4:raise
                time.sleep(2**attempt)
        lost=[i for i in ids if i not in uris]
        if lost:
            if len(ids)==1:raise ValueError("no authoritative product URI "+ids[0])
            for i in lost:fetch([i])
    for j in range(0,len(needed),50):
        fetch(needed[j:j+50])
        if j%500==0:put(cache,js(uris))
    put(cache,js(uris))
    return uris

def adapt(r,uri):
    match=re.search(r"_(\d{8}T\d{6})_N(\d{4})_R(\d{3})_",uri)
    check(match and match[2]==r["processing_baseline"].replace(".","") and
          match[3]==str(r["relative_orbit"]).zfill(3),"PB/orbit mismatch "+r["item_id"])
    assets={}
    for k,b in dict(BKEY,SCL="SCL").items():
        enc=r["raster_scale_offset_nodata"]
        if enc.get("uniform"):
            sc,off,nd=enc["scale"],enc["offset"],enc["nodata"]
        else:
            v=enc["per_band"][b]
            if isinstance(v,dict):
                sc,off,nd=v.get("scale"),v.get("offset"),v.get("nodata")
            else:
                sc,off,nd=v
        url=r["scl_href"] if b=="SCL" else r["band_hrefs"][b]
        check(url and nd==0 and (k=="SCL" or (sc,off)==(.0001,-.1)),"asset encoding")
        assets[aio.BANDS[k]]=dict(href=url,raster_bands=[dict(scale=sc,offset=off,nodata=nd)])
    return dict(item_id=r["item_id"],patch_id=str(r["patch_id"]),date=r["datetime"],assets=assets,
        platform=r["platform"],orbit=match[3],sensing=match[1],processing_baseline=r["processing_baseline"],
        tile=r["mgrs_tile"],product_uri=uri)

def catalog(items,uris,locks):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in items:
        pid=str(r["patch_id"])
        date=dt.date.fromisoformat(r["datetime"][:10])
        if date.isoformat() in locks[pid]["excluded"]:continue
        c=adapt(r,uris[r["item_id"]])
        grouped[pid,season(date),date.year][c["platform"],c["orbit"],c["sensing"]].append(c)
    return {k:list(v.values()) for k,v in grouped.items()}

def owner_map(pairs):
    owner=np.full(pairs[0][1].shape,-1,np.int16)
    s=np.zeros(owner.shape,np.uint8)
    for j,(a,m) in enumerate(pairs):
        take=(owner<0)&m
        s[take]=a[take];owner[take]=j
    return owner,s

def project(source,g,tr,n=128):
    return aio.warp(source,g,outer(tr) if n==256 else tr,n)
def classify(meter,group,g,trs,slot,stage="scl"):
    # Derive donor order from S only. Gather all SCL tiles including same-tile duplicates.
    src={};planes={}
    by=defaultdict(dict)
    for c in sorted(group,key=lambda r:r["item_id"]):
        iid=c["item_id"]
        src[iid]=aio.source(meter,c,"SCL",256,stage,slot,24)
        z,v=project(src[iid],g,trs["S"],256)
        v &= (z>=2)&(z<=11)
        planes[iid]=(z,v)
        by[c["processing_baseline"]].setdefault(c["tile"],[]).append(c)
    def area(c):return int(policy.center(planes[c["item_id"]][1]).sum())
    options=[]
    for pb,b in by.items():
        winners=[min(v,key=lambda c:(-area(c),c["item_id"])) for v in b.values()]
        winners.sort(key=lambda c:(area(c)!=16384,c["tile"],c["item_id"]))
        owner,scl=owner_map([planes[c["item_id"]] for c in winners])
        options.append((summary(scl)["den"],pb,winners,scl))
    _,pb,donors,scl=max(options,key=lambda v:(v[0],v[1]))
    c=donors[0]
    d=dt.date.fromisoformat(c["date"][:10])
    r=dict(year=d.year,date=d.isoformat(),gap=gap(d),utc=c["date"],sensing=c["sensing"],pb=pb,
        platform=c["platform"],orbit=c["orbit"],items=[t["item_id"] for t in donors],
        product_uris=[t["product_uri"] for t in donors],all_ids=sorted(src),
        scl_sha=digest(policy.center(scl).astype("uint8").tobytes()),**summary(scl))
    return r

def assemble(blocks):
    # Same donor for every center band and SCL; never fill one optical band from another tile.
    owner,scl=owner_map([(b["SCL"][0],b["SCL"][1] & np.isin(b["SCL"][0],range(2,12))) for b in blocks])
    rgb=np.zeros((3,256,256),np.float32);observed=np.zeros(owner.shape,bool)
    other=np.zeros((7,128,128),np.float32);masks=np.zeros_like(other,bool)
    for i,b in enumerate(blocks):
        t=owner==i
        observed[t]=np.logical_and.reduce([b[k][1] for k in aio.RGB])[t]
        for j,k in enumerate(aio.RGB):rgb[j,t]=b[k][0][t]
        t=policy.center(t)
        for j,k in enumerate(OTHER):
            other[j,t]=b[k][0][t];masks[j,t]=b[k][1][t]
    frame,x,o,s=policy.canonical_inputs(rgb,observed,scl,other,masks)
    valid=policy.center(observed)&masks.all(0)
    check(np.array_equal(x[valid][:,[2,1,6]],np.clip(policy.center(frame).transpose(1,2,0)[valid],0,1)),"center mismatch")
    return dict(frame=frame,rho=x,valid=o,scl=s,owner=policy.center(owner).copy(),
                context_missing=int((~observed).sum()))

def optical(meter,donors,g,trs,slot):
    projected={arm:[] for arm in trs}
    meta=[]
    for c in donors:
        raw={k:aio.source(meter,c,k,256 if k in (*aio.RGB,"SCL") else 128,"optical",slot,24)
             for k in (*aio.TEN,"SCL")}
        meta.append(dict(item_id=c["item_id"],bands={k:None if a is None else
            dict(crs=a[1]["crs"],window=a[1]["window"],transform=a[1]["transform"],sha=digest(a[0].tobytes()))
            for k,a in raw.items()}))
        for arm,tr in trs.items():
            projected[arm].append({k:project(a,g,tr,256 if k in (*aio.RGB,"SCL") else 128) for k,a in raw.items()})
        if all(np.isin(v[0]["SCL"][0],range(2,12)).all() for v in projected.values()):break
    return {arm:assemble(v) for arm,v in projected.items()},meta

def readslot(pid,s,groups,grids,locks,meter):
    start=time.monotonic()
    slot=label(pid,s);g=grids[pid];lock=locks[pid]
    tr={k:lock[k] for k in ("S","C") if lock[k] is not None}
    sources={};opt_time=0.;scl_time=0.
    def fetch(year):
        nonlocal scl_time
        t=time.monotonic();out=[]
        for v in groups.get((pid,s,year),[]):
            for c in v:sources[c["item_id"]]=c
            r=classify(meter,v,g,tr,slot)
            check(r["date"] not in lock["excluded"] and r["year"]==year,"control leak")
            out.append(r)
        scl_time+=time.monotonic()-t
        return out
    def inspect(r):
        nonlocal opt_time
        t=time.monotonic()
        arms,trace=optical(meter,[sources[k] for k in r["items"]],g,tr,slot)
        opt_time+=time.monotonic()-t
        a=arms["S"]
        check(digest(a["scl"].tobytes())==r["scl_sha"],"SCL changed")
        r["intersection"]=int((a["valid"]&np.isin(a["scl"],range(2,12))).sum())
        if r["intersection"]*100<95*16384:return None
        policy.check_selection(a["scl"],a["valid"],r["num"],r["den"])
        r["source_trace"]=trace
        return arms
    selected,arms,log,n=select(fetch,inspect)
    early,_=replay(log)
    return dict(slot=slot,pid=pid,season=s,selected=selected,early=signature(early),
                full_n=len(log),early_n=n,records=log,arms=arms or {},scl_s=scl_time,
                optical_s=opt_time,worker_s=time.monotonic()-start,calibration=lock["status"])

def holdout(folder,grid,locks,manifest):
    results=[]
    by={r["item_id"]:r for r in manifest}
    for pid,l in locks.items():
        row=dict(pid=pid,first=l["first"],second=l["second"],status=l["status"])
        if l["second"]:
            c=by[l["second"]];f=folder/c["file"]
            check(sha(f)==c["sha256"] and str(c["patch_id"])==pid,"holdout source")
            with np.load(f) as z:
                meta=json.loads(str(z["source_meta"]))
                for arm in ("S","C"):
                    raw={k:project((z[k],meta[k]),grid[pid],l[arm]) for k in (*gh.CH,"SCL")}
                    v=raw["SCL"][1]&np.isin(raw["SCL"][0],[4,5,6])&np.logical_and.reduce([raw[k][1] for k in gh.CH])
                    y=np.stack([raw[k][0] for k in gh.CH],2).clip(0,1)
                    result=gh.measure(z["s0_rho4"],y,z["s0_obs4"],v)
                    if arm=="S":check(np.array_equal(v,z[l["primary"]+"_clear"]) and
                          np.allclose(y[v],z[l["primary"]+"_rho4"][v],rtol=0,atol=1e-6),"S control reprojection drift")
                    row[arm]=result
        results.append(row)
    return results

def threaded(slots,n,grids,locks,groups):
    from collections import deque
    # Each thread owns its HTTP session/GDAL calls. FIFO batches maintain exactly the same GPU order.
    local=threading.local()
    with ExitStack() as stack:
        meters=[];lock=threading.Lock()
        def worker(job):
            if not hasattr(local,"meter"):
                local.meter=aio.Meter()
                with lock:meters.append(local.meter)
            return readslot(*job,groups,grids,locks,local.meter)
        try:
            with ThreadPoolExecutor(max_workers=n) as pool:
                it=iter(slots)
                q=deque(pool.submit(worker,j) for j in list(slots)[:0])
                for _ in range(min(len(slots),2*n)):q.append(pool.submit(worker,next(it)))
                while q:
                    r=q.popleft().result()
                    j=next(it,None)
                    if j:q.append(pool.submit(worker,j))
                    yield r
        finally:
            for meter in meters:meter.close()
