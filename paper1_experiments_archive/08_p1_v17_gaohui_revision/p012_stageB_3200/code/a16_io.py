"""A16 immutable parents, atomic products, attributed Range reads and one-pass warps."""
import csv, datetime as dt, gzip, hashlib, io, json, os, re, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RID = os.getenv("RUN_ID", "")
RUN = ROOT/"runs"/RID
W = RUN/"work"
A1 = "a1_00109_20261229T1125Z_e8392f4c435d"
A15 = "a15_00109_20261229T1430Z_e8392f4c435d"
REMOTE = ROOT.as_posix() == "/opt/dlami/nvme/p012_00109"
def parent(r):
    base = ROOT/"runs"/r
    return (base if REMOTE else base/"restored"/"runs"/r)/"work"
OLD, PRE = parent(A1), parent(A15)
BANDS = dict(zip("B2 B3 B4 B5 B6 B7 B8 B8A B11 B12 SCL".split(),
                 "blue green red rededge1 rededge2 rededge3 nir nir08 swir16 swir22 scl".split()))
RGB = ("B4","B3","B8")
TEN = tuple(BANDS)[:-1]
SEAS = ("DJF","MAM","JJA","SON")
def check(ok, why):
    if not ok:
        raise ValueError(why)
def active():
    check(REMOTE and re.fullmatch(r"a16_00109_\d{8}T\d{6}Z_[a-f0-9]{8,16}",RID)
          and RUN.resolve()==RUN and W.resolve()==W and W.is_dir()
          and os.getenv("P012_RUN")==str(RUN) and os.getenv("P012_R")==str(ROOT), "unsafe run")
def guard():
    active()
    hb = RUN/"state/heartbeat.json"
    check(not (RUN/"state/STOP.json").exists() and hb.exists()
          and time.time()-hb.stat().st_mtime < 20, "STOP or stale Spot heartbeat")
    for p in (RUN/"outbox").glob("*.ready"):
        if time.time()-p.stat().st_mtime>60:
            ack = RUN/"ack"/p.stem
            start=time.monotonic()
            while not ack.exists() or ack.read_bytes()!=p.read_bytes():
                check(not (RUN/"state/STOP.json").exists() and time.time()-hb.stat().st_mtime<20,
                      "watchdog stopped while waiting for ACK")
                check(time.monotonic()-start<120,"pull ACK backlog")
                time.sleep(2)
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def load(p):
    return json.loads(p.read_bytes())
def enc(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
def dumps(x):
    return json.dumps(x, default=enc, ensure_ascii=False, allow_nan=False)
def save(name,data):
    active()
    p=W/name
    check(p.resolve().is_relative_to(W), "bad path")
    p.parent.mkdir(exist_ok=True,parents=True)
    part=p.with_suffix(p.suffix+".part")
    with part.open("wb") as f:
        if p.suffix==".npz":
            np.savez_compressed(f,**data)
        else:
            if p.suffix==".csv":
                check(data,"empty "+name)
                s=io.StringIO(newline="")
                wr=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
                wr.writeheader()
                for r in data:
                    wr.writerow({k:dumps(v) if isinstance(v,(dict,list,tuple,np.ndarray)) else v for k,v in r.items()})
                data=s.getvalue()
            elif p.suffix==".json": data=dumps(data)
            f.write(data.encode("utf8") if isinstance(data,str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part,p)
    return p
def packet(step,files):
    active()
    import common
    check(common.RUN==RUN and common.R==ROOT, "common root mismatch")
    batch=list(files)
    # Durable incremental HTTP log slices for Spot interruption recovery.
    log=W/"http_events.jsonl"
    cursor=RUN/"state/http_offset"
    off=int(cursor.read_text()) if cursor.exists() else 0
    if step!="seal" and log.exists() and log.stat().st_size>off:
        with log.open("rb") as f:
            f.seek(off)
            data=f.read()
        delta=RUN/"state"/("http_%012d.jsonl"%off)
        common.atomic_write_bytes(delta,data)
        batch.append(delta)
    rec=common.emit_packet(step,batch,record_count=len(files),completed_keys=[step])
    if len(batch)>len(files):common.atomic_write_text(cursor,str(off+len(data)))
    return rec
def key(r): return str(r["patch_id"]), r["season"]
def target(r): return PRE/"targets"/str(r["patch_id"])/(r["season"]+".npz")
def tag(r): return "_".join(key(r))
@lru_cache(None)
def candidates():
    files=sorted((OLD/"candidates_by_patch").glob("*.jsonl.gz"))
    if not files: files=[OLD/"candidate.jsonl.gz"]
    out={}
    for p in files:
        with gzip.open(p) as f:
            for line in f:
                c=json.loads(line)
                out[str(c["patch_id"]),c["item_id"]]=c
    check(len(out)==6671,"wrong candidate version")
    return out
def item(r): return candidates()[str(r["patch_id"]),r["item_id"]]
@lru_cache(None)
def grids(): return load(OLD/"grid.json")
def grid(r): return grids()[str(r["patch_id"])]
def newsel():
    a=rows(PRE/"selection.csv")
    check(len(a)==len(set(map(key,a)))==148,"slot coverage")
    return a
def center(a,n):
    i=(a.shape[-1]-n)//2
    check(i>=0 and a.shape[-1]==a.shape[-2]==2*i+n,"bad center")
    return a[...,i:i+n,i:i+n]
def affine(g,size=128):
    return [10.,0.,g["center_easting"]-5*size,0.,-10.,g["center_northing"]+5*size]

def event(data):
    active()
    rec=dict(run_id=RID,utc=dt.datetime.now(dt.timezone.utc).isoformat(),**data)
    with (W/"http_events.jsonl").open("a",encoding="utf8") as f:
        f.write(dumps(rec)+"\n")
def reuse(r,source):
    event(dict(step="reuse",slot_or_control=tag(r),item_id=r["item_id"],band="ALL",
               attempt=1,method="LOCAL",status=0,range_req="",content_range="",bytes_sent=0,
               content_length=source.stat().st_size,etag_or_version=sha(source),retry_count=0,
               final_error="",cache_status="parent",elapsed_s=0,parent_run_id=A15,source_sha256=sha(source)))

class Meter:
    """One loopback server per job. Bind every request to immutable operation metadata."""
    def __init__(self):
        import requests, threading, http.server
        self.keys={}
        self.events=[]
        self.session=requests.Session()
        self.session.trust_env=False
        self.versions={}
        self.lock=threading.Lock()
        owner=self
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def handle_cog(self):
                token=self.path.split("?")[0]
                if token not in owner.keys:
                    self.send_error(404)
                    return
                url,meta=owner.keys[token]
                rng=self.headers.get("Range","")
                method=self.command
                for attempt in range(1,4):
                    start=time.monotonic()
                    st,n,cl,cr,et,err,body=599,0,0,"","","",b""
                    headers={}
                    try:
                        guard()
                        req={"Accept-Encoding":"identity"}
                        if method=="GET":
                            check(re.fullmatch(r"bytes=\d+-\d+",rng),"missing/split range")
                            req["Range"]=rng
                        with owner.session.request(method,url,headers=req,timeout=(8,45),
                                                   stream=True,allow_redirects=False) as res:
                            st=res.status_code
                            cr=res.headers.get("Content-Range","")
                            et=res.headers.get("ETag") or res.headers.get("x-amz-version-id","")
                            cl=int(res.headers.get("Content-Length",0))
                            check(st==(206 if method=="GET" else 200) and et,"status/version")
                            check(owner.versions.setdefault(url,et)==et,"source changed")
                            if method=="GET":
                                lo,hi=map(int,rng[6:].split("-"))
                                a,b,total=map(int,re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",cr).groups())
                                check(a==lo and b==min(hi,total-1) and b-a+1==cl and 0<cl<=33554432,"invalid range")
                                chunks=[]
                                for chunk in res.iter_content(65536):
                                    n+=len(chunk)
                                    chunks.append(chunk)
                                check(n==cl,"short range")
                                body=b"".join(chunks)
                            headers={k:res.headers[k] for k in ("Content-Type","Content-Length","Accept-Ranges",
                                     "Content-Range","ETag","Last-Modified") if k in res.headers}
                    except Exception as ex:
                        err=type(ex).__name__
                    retry=bool(err and attempt<3 and (st>=500 or st==429))
                    ev=dict(meta,attempt=attempt,method=method,status=st,range_req=rng,content_range=cr,
                            bytes_sent=n,content_length=cl,etag_or_version=et,retry_count=attempt-1,
                            final_error=err if not retry else "",attempt_error=err,elapsed_s=time.monotonic()-start)
                    with owner.lock:
                        event(ev)
                        owner.events.append(ev)
                    if retry:
                        time.sleep(attempt)
                        continue
                    if err:
                        self.send_error(502)
                        return
                    self.send_response(st)
                    for k,v in headers.items(): self.send_header(k,v)
                    self.end_headers()
                    if body:self.wfile.write(body)
                    return
            do_HEAD=do_GET=handle_cog
        self.server=http.server.HTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,args=(.05,),daemon=True)
        self.thread.start()
    def link(self,c,band,step,label):
        url=c["assets"][BANDS[band]]["href"]
        check(url.startswith("https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/") and url.endswith(".tif") and "?" not in url,"non-public asset")
        name=f"/{os.getpid()}_{len(self.keys)}.tif"
        self.keys[name]=(url,dict(step=step,slot_or_control=label,item_id=c["item_id"],band=band,
                                   cache_status="isolated" if step=="cold_bench" else "network",
                                   asset_hash=hashlib.sha256(url.encode()).hexdigest()))
        return f"http://127.0.0.1:{self.server.server_port}"+name
    def __enter__(self):return self
    def __exit__(self,*exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.session.close()

def physical(a,meta):
    if meta["band"]=="SCL":return a.astype("float32")
    return a.astype("float32")*np.float32(meta["scale"])+np.float32(meta["offset"])

def source(meter,c,band,size,step,label,pad=16):
    import rasterio as rio, rasterio.warp as rw
    from rasterio.windows import Window
    guard()
    g=grid(c)
    rb=c["assets"][BANDS[band]]["raster_bands"][0]
    if band!="SCL":
        check((rb.get("scale"),rb.get("offset"))==(.0001,-.1) and c["processing_baseline"] in ("05.00","05.11")
              and c.get("earthsearch_boa_offset_applied") not in (True,"true"),"radiometry changed")
    url=meter.link(c,band,step,label)
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="155",
                 GDAL_HTTP_MULTIRANGE="SERIAL",VSI_CACHE="FALSE",GDAL_HTTP_MAX_RETRY="0"):
        with rio.open(url,sharing=False) as ds:
            left,top=affine(g,size)[2::3]
            b=rw.transform_bounds(g["crs"],ds.crs,left,top-size*10,left+size*10,top,densify_pts=21)
            pts=[~ds.transform*(x,y) for x in (b[0],b[2]) for y in (b[1],b[3])]
            x,y=np.maximum(0,np.floor(np.min(pts,0)).astype(int)-pad)
            xx,yy=np.minimum([ds.width,ds.height],np.ceil(np.max(pts,0)).astype(int)+pad)
            if xx<=x or yy<=y:return None
            win=Window(int(x),int(y),int(xx-x),int(yy-y))
            raw=ds.read(1,window=win)
            nd=rb.get("nodata",ds.nodata)
            check(nd==0 and ds.nodata in (None,0),"nodata conflict")
            check(band=="SCL" or (ds.scales[0],ds.offsets[0])==(1.,0.) or
                  np.allclose([ds.scales[0],ds.offsets[0]],[rb["scale"],rb["offset"]],atol=1e-9,rtol=0),
                  "TIFF/STAC radiometry mismatch")
            meta=dict(band=band,crs=str(ds.crs),transform=list(ds.window_transform(win))[:6],
                      window=[x,y,xx-x,yy-y],native_transform=list(ds.transform)[:6],nodata=nd,
                      scale=rb.get("scale"),offset=rb.get("offset"),raster_bands=rb,
                      tiff_scales=ds.scales,tiff_offsets=ds.offsets,PB=c["processing_baseline"],
                      tags={k:v for k,v in ds.tags().items() if not re.search("key|secret|token|signature",k+v,re.I)},
                      band_tags={k:v for k,v in ds.tags(1).items() if not re.search("key|secret|token|signature",k+v,re.I)})
            return raw,meta

def warp(src,g,tr,size=128):
    import rasterio.warp as rw
    from affine import Affine
    dst=np.full((size,size),-9999.,np.float32)
    if src is None:return dst,dst!=-9999
    a,m=src
    vals=np.where(a!=m["nodata"],physical(a,m),np.float32(-9999))
    rw.reproject(vals,dst,src_transform=Affine(*m["transform"]),src_crs=m["crs"],src_nodata=-9999.,
                 dst_transform=Affine(*tr),dst_crs=g["crs"],dst_nodata=-9999.,
                 resampling=rw.Resampling.nearest if m["band"]=="SCL" else rw.Resampling.bilinear)
    return dst,dst!=-9999
