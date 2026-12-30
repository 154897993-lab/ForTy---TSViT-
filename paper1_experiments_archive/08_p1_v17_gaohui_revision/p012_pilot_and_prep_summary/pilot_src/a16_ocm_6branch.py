"""Fixed A15 item identities. Paired context experiments and fresh-process network benchmark."""
from a16_io import *
from a16_engineering import replay, ordered, group
import subprocess, inspect
from collections import Counter

SIZES=(128,256,512)
BINS=("5_20","20_50","50_100")
SEED="A16-00109-v1"
def sortkey(r,kind):
    return hashlib.sha256(f"{SEED}|{kind}|{tag(r)}|{r['item_id']}".encode()).hexdigest()
def sample():
    sel=newsel()
    extreme={key(r) for r in rows(PRE/"mask_agreement.csv") if float(r["scl_cloud_frac_full"])>.9
             and float(r["ocm_123_frac_valid"])<.05}
    check(len(extreme)==15 and {("91420","SON"),("142291","MAM"),("159865","DJF"),("159865","SON")}<=extreme,"extremes")
    cases=[dict(r,stratum="extreme") for r in sel if key(r) in extreme]
    strata=[]
    for s in SEAS:
        for b in BINS:
            x=sorted([r for r in sel if r["season"]==s and r["bin"]==b and key(r) not in extreme],
                     key=lambda r:sortkey(r,"control"))
            strata.append(dict(season=s,bin=b,available=len(x),chosen=[tag(r) for r in x[:2]]))
            cases.extend(dict(r,stratum="control") for r in x[:2])
    bench=[]
    for b in BINS:
        bench.extend(sorted([r for r in sel if r["bin"]==b],key=lambda r:sortkey(r,"bench"))[:4])
    check(len(set(map(key,bench)))==12,"cold sample")
    for r in cases+bench:
        with np.load(target(r)) as z:check(str(z["item_id"])==r["item_id"],"A15 item mismatch")
    return cases,bench,strata

def donors(r):
    c=item(r)
    v=ordered([t for t in candidates().values() if group(t)==group(c)])
    check(v[0]["item_id"]==r["item_id"],"wrong primary")
    return v
def context(meter,v,size,step,bench=False):
    """Read one primary, then fill only uncovered pixels from the same acquisition."""
    c=v[0];g=grid(c)
    bands=TEN if bench else RGB+("SCL",)
    sizes={k:size if k in RGB or not bench else 128 for k in bands}
    out={k:np.zeros((n,n),np.float32) for k,n in sizes.items()}
    filled=np.zeros((size,size),bool)
    owners=np.full((size,size),-1,np.int16)
    visited=[]
    for j,t in enumerate(v):
        if filled.all():break
        visited.append(t["item_id"])
        z={k:warp(source(meter,t,k,n,step,tag(c)+"_"+str(size),6),g,affine(g,n),n)
           for k,n in sizes.items()}
        ok=np.logical_and.reduce([z[k][1] for k in RGB])
        if bench:
            center(ok,128)[:] &= np.logical_and.reduce([z[k][1] for k in TEN if k not in RGB])
        else:
            ok &= z["SCL"][1] & (z["SCL"][0]>=2) & (z["SCL"][0]<=11)
        use=ok&~filled
        for k,n in sizes.items():
            take=center(use,n)
            out[k][take]=z[k][0][take]
        filled|=use
        owners[use]=j
    return out,filled,owners,visited

def cold_one(payload):
    import resource, rasterio, rasterio.warp
    v,size=payload
    guard()
    with Meter() as meter:
        start=time.monotonic()
        _,valid,owner,vis=context(meter,v,size,"cold_bench",True)
        elapsed=time.monotonic()-start
        events=meter.events
    check(events and all(not e["final_error"] for e in events),"cold request failed")
    return dict(slot=tag(v[0]),item_id=v[0]["item_id"],size=size,requests=len(events),
                gets=sum(e["method"]=="GET" for e in events),
                bytes=sum(e["bytes_sent"] for e in events),seconds=elapsed,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                extra_tile_read=len(vis)>1,secondary_pixels=int((owner>0).sum()),
                missing_fraction=1-valid.mean(),center_valid=center(valid,128).mean(),items=vis)
def bench_summary(records):
    result={}
    for size in SIZES:
        a=[r for r in records if r["size"]==size]
        check(len(a)==12 and len(set(r["slot"] for r in a))==12,"cold coverage")
        result[str(size)]={k:sum(r[k] for r in a) for k in ("requests","gets","bytes","seconds")}
        z=result[str(size)]
        z.update(ratio=z["bytes"]/result["128"]["bytes"],cross_read_rate=np.mean([r["extra_tile_read"] for r in a]),
                 max_rss_kib=max(i["peak_rss_kib"] for i in a),estimated_80592_bytes=z["bytes"]*6716,
                 estimated_80592_requests=z["requests"]*6716,estimated_serial_hours=z["seconds"]*6716/3600)
    return result
def bench():
    _,benchmarks,_=sample()
    results=[]
    for j,r in enumerate(benchmarks):
        v=donors(r)
        # New process, new GDAL cache, proxy port and HTTP session per slot and size.
        for n in SIZES[j%3:]+SIZES[:j%3]:
            guard()
            res=subprocess.run([sys.executable,"-B",__file__,"--cold-child"],input=dumps([v,n]),
                               text=True,stdout=subprocess.PIPE,check=True)
            results.append(json.loads(res.stdout.strip().splitlines()[-1]))
        packet("cold_"+tag(r),[save("cold/"+tag(r)+".json",results[-3:])])
    out=dict(method="36 fresh processes; client cold only, CDN cache not controlled; balanced 4/bin",
             seed=SEED,records=results,summary=bench_summary(results),unit_prices=None,
             scope="Selected ten optical bands only; no SCL/STAC, GPU, storage or egress pricing")
    packet("cold_done",[save("ocm_cold_io_bench.json",out)])

def frame(boa,valid,size,clip):
    x=center(boa,size).copy()
    if clip:np.clip(x,0,1,out=x)
    x[:,~center(valid,size)]=-1
    return np.ascontiguousarray(x,dtype=np.float32)
def texture(x,m):
    return float(np.mean([band[m].astype(float).var() for band in x])) if m.any() else None
def metric(p,ref,scl,m):
    sc=np.isin(scl,[3,8,9,10])
    oc=p>0
    tp,fp,fn,tn=[int((m&k).sum()) for k in [sc&oc,~sc&oc,sc&~oc,~sc&~oc]]
    n=int(m.sum())
    check(tp+fp+fn+tn==n and n>0,"mask domain")
    return dict(n=n,tp=tp,fp=fp,fn=fn,tn=tn,iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                cloud_shadow=(tp+fp)/n,thick=float((p[m]==1).mean()),thin=float((p[m]==2).mean()),
                shadow=float((p[m]==3).mean()),changed=float((p[m]!=ref[m]).mean()))
def infer(x,bs):
    import torch,omnicloudmask as ocm
    with torch.inference_mode():
        out=np.asarray(ocm.predict_from_batch(np.ascontiguousarray(x,dtype=np.float32),
              batch_size=bs,inference_device="cuda",inference_dtype=torch.float32,
              no_data_value=-1.0,apply_no_data_mask=True,destination_model_dir=str(ROOT/"models/ocm"),
              model_download_source="hugging_face"))
    check(out.shape==(len(x),1,*x.shape[-2:]) and np.isin(out,[0,1,2,3]).all(),"OCM output")
    return out[:,0].astype(np.uint8)
def model_lock():
    import torch,omnicloudmask as ocm
    expected=load(PRE/"ocm_manifest.json")
    check(ocm.__version__=="1.8.1" and torch.cuda.is_available(),"OCM runtime")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    files={p.name:sha(p) for p in (ROOT/"models/ocm").rglob("*.safetensors")}
    check(files=={t["name"]:t["sha256"] for t in expected["files"]},"OCM files")
    folder=Path(ocm.__file__).resolve().parent
    src={str(f.relative_to(folder)):sha(f) for f in folder.rglob("*.py")}
    lines={}
    for f in folder.rglob("*.py"):
        hits=[(j,l.strip()) for j,l in enumerate(f.read_text("utf8").splitlines(),1)
              if re.search("no_data_value|apply_no_data_mask|normalize|nan_to_num|clamp|percentile",l,re.I)
              and not re.search("secret|token|key",l,re.I)]
        if hits:lines[str(f.relative_to(folder))]=hits
    return dict(version=ocm.__version__,weights=files,torch=str(torch.__version__),dtype="float32",
                tf32=False,channels=RGB,signature=str(inspect.signature(ocm.predict_from_batch)),
                source_hash=src,preprocessing_evidence=lines)
def negative_probe(boa,valid):
    # Compare negative valid pixels against the exact sentinel on identical background.
    import torch
    base=frame(boa,valid,128,False)
    x=np.stack([base.copy() for _ in range(4)])
    for i,v in enumerate((-.03,-1.,0.,.03)):x[i,:,40:88,40:88]=v
    traces=[]
    def before(module,args):
        if not args or len(traces)>=8:return
        v=args[0]
        if not isinstance(v,torch.Tensor) or v.ndim!=4 or v.shape[:2]!=(4,3):return
        block=v.detach().float()[:,:,v.shape[2]//2-4:v.shape[2]//2+4,v.shape[3]//2-4:v.shape[3]//2+4]
        check(bool(torch.isfinite(block).all()),"non-finite OCM input")
        traces.append(dict(module=type(module).__name__,shape=list(v.shape),
                           center_means=block.mean((2,3)).cpu().tolist()))
    hook=torch.nn.modules.module.register_module_forward_pre_hook(before)
    try:y=infer(x,4)
    finally:hook.remove()
    return dict(values=[-.03,-1.,0.,.03],counts=[np.bincount(p[40:88,40:88].ravel(),minlength=4) for p in y],
                model_input_traces=traces,trace_status="observed" if traces else "REVIEW_NO_HOOK",
                negative_vs_nodata_changed=int((y[0]!=y[1]).sum()),
                note="Class zero can be clear or masked; inspect preprocessing_evidence, do not infer validity from label alone.")
def prepare(meter,r):
    out,valid,owner,visited=context(meter,donors(r),512,"ocm_context")
    boa=np.stack([out[k] for k in RGB])
    scl=out["SCL"].astype(np.uint8)
    with np.load(target(r)) as z:
        dual=center(valid,128)&z["O_target"]&z["D_s"]&z["OCM_valid"]
        check(dual.any(),"missing center")
        diff=abs(center(boa,128).clip(0,1)-z["rho"][...,[2,1,6]].transpose(2,0,1))[:,dual]
        center_error=float(diff.max())
        check(np.allclose(z["affine"],affine(grid(r)),atol=1e-7,rtol=0),"center affine")
        for n in SIZES:
            tr=affine(grid(r),n)
            tr[2]+=(n-128)*5
            tr[5]-=(n-128)*5
            check(np.allclose(tr,z["affine"],atol=1e-7,rtol=0),"nested center")
        ds=int((center(scl,128)[dual]!=z["SCL"][dual]).sum())
        return dict(boa=boa,valid=valid,owner=owner,scl=scl,dual=dual,baseline=z["OCM"],
                    visited=visited,center_error=center_error,scl_mismatch=ds)
def process_batch(batch,predict):
    result=[{} for _ in batch]
    for n in SIZES:
        for clip in (True,False):
            name=("clip" if clip else "raw")+str(n)
            xs=np.stack([frame(a["boa"],a["valid"],n,clip) for a in batch])
            one=np.stack([predict(x[None],1)[0] for x in xs])
            together=predict(xs,len(xs))
            for a,p,q in zip(result,one,together):
                a[name]=center(p,128).copy()
                a["diff_"+name]=int((p!=q).sum())
    return result
def main():
    guard()
    cases,_,strata=sample()
    lock=model_lock()
    packet("ocm_plan",[save("ocm_plan.json",dict(seed=SEED,strata=strata,
          slots=[(tag(r),r["item_id"],r["stratum"]) for r in cases])),save("ocm_runtime.json",lock)])
    records=[]
    with Meter() as meter:
        for j in range(0,len(cases),4):
            guard()
            groupcases=cases[j:j+4]
            batch=[prepare(meter,r) for r in groupcases]
            if j==0:
                packet("negative_probe",[save("ocm_negative_probe.json",negative_probe(batch[0]["boa"],batch[0]["valid"]))])
            preds=process_batch(batch if len(batch)>1 else batch*2,infer)
            for r,a,p in zip(groupcases,batch,preds):
                m=a["dual"]
                raw=center(a["boa"],128)
                branch=[]
                for n in SIZES:
                    for clip in (True,False):
                        name=("clip" if clip else "raw")+str(n)
                        v=frame(a["boa"],a["valid"],n,clip)
                        valid=center(a["valid"],n)
                        result=metric(p[name],p["clip128"],center(a["scl"],128),m)
                        branch.append(dict(slot=tag(r),item_id=r["item_id"],stratum=r["stratum"],bin=r["bin"],
                            branch=name,batch_n=max(2,len(batch)),batch_diff=p["diff_"+name],
                            center_max_delta=a["center_error"],scl_mismatch=a["scl_mismatch"],
                            a15_label_diff=int((p["clip128"][m]!=a["baseline"][m]).sum()),
                            changed_vs_raw128=float((p[name][m]!=p["raw128"][m]).mean()),
                            changed_vs_raw512=float((p[name][m]!=p["raw512"][m]).mean()),
                            texture_variance=texture(v,valid),center_texture=texture(center(v,128),m),
                            saturation_all3=float((raw[:,m]>=1).all(0).mean()),
                            saturation_any=float((raw[:,m]>=1).any(0).mean()),
                            negative_share=float((raw[:,m]<0).mean()),context_missing=1-valid.mean(),
                            context_secondary=float((center(a["owner"],n)>0).mean()),**result))
                records.extend(branch)
                stem="ocm/"+tag(r)
                packet("ocm_"+tag(r),[save(stem+".npz",dict(a,**p,affine512=affine(grid(r),512),
                        crs=grid(r)["crs"],item_id=r["item_id"])),save(stem+".json",branch)])
    check(model_lock()["weights"]==lock["weights"],"OCM model changed")
    packet("ocm_done",[save("ocm_6branch.csv",records)])
def selftest():
    cases,benchmarks,strata=sample()
    check(len(strata)==12 and sum(r["stratum"]=="extreme" for r in cases)==15,"strata")
    check(sum(r["changed_vs_A1"]=="True" for r in cases[:15])==4,"not current A15")
    a=np.ones((3,512,512),np.float32)*1.15
    a[:,255,255]=-.07
    m=np.ones((512,512),bool);m[256,256]=False
    z=frame(a,m,128,False)
    check(z[0,63,63]<0 and z[1,64,64]==-1 and z.max()>1 and frame(a,m,128,True).max()==1,"DN")
    batch=[dict(boa=a,valid=m)]*2
    p=process_batch(batch,lambda v,bs:(v[:,0]>1).astype("uint8"))
    check(len(p[0])==12 and all(x["diff_raw256"]==0 for x in p),"batch")
    t=metric(p[0]["raw256"],p[0]["clip128"],np.full((128,128),8),center(m,128))
    check(t["tp"]==16382 and t["fn"]==1,"masked")
    for r in cases+benchmarks:donors(r)
    print("ocm plan PASS",len(cases),len(benchmarks),"synthetic only")
if __name__=="__main__":
    if "--selftest" in sys.argv:selftest()
    elif "--cold-child" in sys.argv:print(dumps(cold_one(json.load(sys.stdin))))
    elif "--bench" in sys.argv:bench()
    else:main()
