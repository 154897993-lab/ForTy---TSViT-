"""Frozen A2 definitions and label-independent selection. Pure NumPy except model helper."""
import csv, hashlib, json, io, os, sys, time, datetime as dt
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE.name=="tools"
B=HERE.parent if LOCAL else Path("/opt/dlami/nvme/p012_stageB_prep")
L=B.parent/"p012_pilot_00109" if LOCAL else B.parent/"p012_00109"
if LOCAL:sys.path.insert(0,str(L/"src"))
import a16_io as aio
import a16_grid_h4 as gh
import stageb_policy as policy
V=B/"a2_00109_va"
I=HERE/"inputs"
OUT=V/"output"
NORM="bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
REF="6f58c38463e1c456da6a11accccf71d1c785bb63ec6420b446934d762bd00c34"
STAC="762dd459a764d0e53de4319b02251dee485d79f270a635c6bb1f126bfa846584"
RAW="3c9b3a12358a64a7c1bada70800a14dce9c16d63b87690bbbe7f68144c4ed5a3"
SEAS=("DJF","MAM","JJA","SON")
METHOD=("A","A+R","DualSup","CAC")
MODELS=[f"{family}{j}" for family in ("A","DualSup","CACstar") for j in range(13,16)]
YEARS=(2020,2019,2021)
LEVELS=(4,8,16)
SPECIAL=("159865_DJF","159865_SON","16370_JJA","16370_SON","20417_SON","165560_SON")
MAIN=("common","fixed_S_cloud")
TERMS=("G_A","G_A+R","G_DualSup","G_CAC","D_A+R-A","D_DualSup-A","D_CAC-A","D_CAC-DualSup","D_DualSup-A+R")
CONFIG=dict(stage="A2_00109_VA_v1",grid_gate="FAIL",stage_B_authorized=False,
 points=37,slots=148,shard=109,years=YEARS,seasons=SEAS,arms={"S":"north H4b south H1_round",
 "C":"first reliable A16 original then supplement; left+10dx top-10dy"},
 control="exclude all A16 dates per patch; second reliable only for holdout",
 selection="S only; complete year and replay complete distance ties; same items C",
 anchor_months=[1,4,7,10],anchor_day=15,december_next_january=True,valid_min=.95,
 bins=[.05,.2,.5,1],scl_cloud=[3,8,9,10],ocm="1.8.1 raw256 single reference plus batch guard",
 bands=aio.TEN,OCM_channels=aio.RGB,models=MODELS,methods=METHOD,batch=16,
 fp32=True,tf32=False,amp=False,atol=1e-5,rtol=1e-5,bootstrap=5000,rng=13,
 min_sites=20,min_draws=4750,domains=MAIN,terms=TERMS,G_pp=1.,D_pp=.5,
 concurrency=LEVELS,default_sample=3200,full=20148,full_slots=80592,rate15h=1.79,rate10h=2.69,
 norm_sha=NORM,b0_sha=REF,stac_sha=STAC,raw_sha=RAW)
def check(x,msg):
    if not x:raise ValueError(msg)
def sha(p):return aio.sha(p)
def read(p):return aio.rows(p)
def load(p):return json.loads(p.read_bytes())
def js(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,default=aio.enc,separators=(",",":")).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def csvdata(rows):
    check(len(rows),"no rows")
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
    w.writeheader()
    for r in rows:w.writerow({k:js(v).decode() if isinstance(v,(list,dict,tuple,np.ndarray)) else v for k,v in r.items()})
    return f.getvalue().encode("utf8")
def npz(**kw):
    f=io.BytesIO();np.savez_compressed(f,**kw);return f.getvalue()
def put(p,data):
    check(not LOCAL and p.resolve().is_relative_to(V) and V.resolve()==V,"isolated output only")
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+".part")
    with t.open("wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
    return p
def label(pid,season):return str(pid)+"_"+season
def shifted(tr,dx,dy):
    a=list(tr);a[2]+=10*dx;a[5]-=10*dy
    return a
def static(g):return gh.transforms(g)["H4b" if float(g["lat"])>=0 else "H1_round"]
def outer(tr):return shifted(tr,-64,-64)
def controls(grid,obs):
    lock={}
    for pid,g in grid.items():
        name="H4b" if float(g["lat"])>=0 else "H1_round"
        q=[r for r in obs if str(r["patch_id"])==pid and r["hypothesis"]==name]
        check(q and [r["control_set"] for r in q]==sorted(r["control_set"] for r in q),"control order")
        dates=[r["utc_date"] for r in q]
        check(len(set(dates))==len(dates),"duplicate controls")
        ok=[r for r in q if r["reliable"]=="True"]
        tr=static(g)
        check(all(np.allclose(tr,json.loads(r["affine"]),atol=1e-7,rtol=0) for r in q),"grid drift")
        first=ok[0] if ok else None
        second=ok[1] if len(ok)>1 else None
        e=[float(first[u]) for u in ("dx","dy")] if first else None
        lock[pid]=dict(primary=name,S=tr,C=shifted(tr,*e) if e else None,e1=e,
            status="calibrated" if first else "missing_calibration",excluded=dates,
            first=first["item_id"] if first else None,second=second["item_id"] if second else None)
    check(len(lock)==37 and sum(bool(z["first"]) for z in lock.values())==36 and
          sum(bool(z["second"]) for z in lock.values())==32,"control population")
    return lock
def season(d):return SEAS[d.month%12//3]
def gap(d):
    anchor=dt.date(d.year+int(d.month==12),1+3*SEAS.index(season(d)),15)
    return (d-anchor).days
def binof(n,d):
    if d==0:return "empty"
    for threshold,name in ((50,"50_100"),(20,"20_50"),(5,"5_20")):
        if 100*n>=threshold*d:return name
    return "lt5"
def summary(scl):
    center=policy.center(scl)
    den=int(np.isin(center,range(2,12)).sum())
    num=int(np.isin(center,CONFIG["scl_cloud"]).sum())
    return dict(num=num,den=den,q=num/den if den else None,bin=binof(num,den),
                eligible=den*100>=95*16384 and num*100>=den*5)
def order(r):return (abs(r["gap"]),-r["den"],r["utc"],r["items"])
def choose_full(records):
    # UTC day representative BEFORE any cloud threshold.
    dates=defaultdict(list)
    for r in records:dates[r["date"]].append(r)
    reps=[min(v,key=order) for v in dates.values()]
    return sorted((r for r in reps if r["eligible"]),key=order)
def replay(records):
    # Independent traversal. Only stop after closing the entire current distance layer.
    visited=0
    for year in YEARS:
        layers=defaultdict(list)
        for r in records:
            if r["year"]==year:layers[abs(r["gap"])].append(r)
        for k in sorted(layers):
            v=layers[k];visited+=len(v)
            days={}
            for r in v:
                d=r["date"]
                if d not in days or order(r)<order(days[d]):days[d]=r
            for r in sorted(days.values(),key=order):
                if not r["eligible"]:continue
                check(r.get("optical") in ("pass","reject"),"unchecked prior candidate")
                if r["optical"]=="pass":return r,visited
    return None,visited
def signature(r):
    return dict(items=r["items"],date=r["date"],bin=r["bin"],fallback=r["year"]-2020,
                no_candidate=False,num=r["num"],den=r["den"]) if r else dict(
                    items=[],date=None,bin=None,fallback=None,no_candidate=True,num=0,den=0)
def select(fetch,inspect):
    log=[]
    for year in YEARS:
        records=fetch(year)  # network errors must propagate
        log.extend(records)
        for r in choose_full(records):
            payload=inspect(r)
            r["optical"]="pass" if payload is not None else "reject"
            if payload is not None:
                alt,n=replay(log)
                check(signature(alt)==signature(r),"early mismatch")
                return signature(r),payload,log,n
    alt,n=replay(log);check(alt is None,"no-candidate mismatch")
    return signature(None),None,log,n

def confusion(y,p,v):
    # p = [methods,3,H,W], labels and predictions are original IDs.
    a=p.reshape(-1,*y.shape)[:,v].astype(np.int32)
    check(not a.size or (a.min()>=1 and a.max()<=8),"class ID")
    u=9*y[v].astype(np.int32)+a+81*np.arange(len(a))[:,None]
    return np.bincount(u.ravel(),minlength=len(a)*81).reshape(*p.shape[:-2],9,9)
def masks(V,s,c):
    vs=V&s["valid"]&np.isin(s["scl"],range(2,12))
    cs=vs&np.isin(s["scl"],CONFIG["scl_cloud"])
    out={"all_S_V":V,"all_S_valid":vs,"all_S_cloud":cs}
    if c is None:return out
    vc=V&c["valid"]&np.isin(c["scl"],range(2,12))
    cc=vc&np.isin(c["scl"],CONFIG["scl_cloud"])
    both=vs&vc
    out.update(common=both,fixed_S_cloud=both&cs,cloud_intersection=cs&cc,
               natural_S=vs,natural_C=vc,natural_cloud_S=cs,natural_cloud_C=cc,
               fixed_S_ocm=both&(s["ocm"]>0),ocm_intersection=both&(s["ocm"]>0)&(c["ocm"]>0))
    return out
def tally(y,V,s,c,base,sp,cp):
    out={};changes={}
    for name,v in masks(V,s,c).items():
        pred=[base,sp] if name.startswith("all_S") else [base,sp,cp]
        cm=confusion(y,np.stack(pred),v)
        check(np.all(cm.sum(-1)==cm[0,0,0].sum(-1)) and cm[0,0,0].sum()==v.sum(),"support drift")
        out[name]=cm
        if len(pred)==3:changes[name]=np.count_nonzero((sp!=cp)&v,axis=(-2,-1)).tolist()
    return out,changes
def triplet(cm):
    diag=np.diagonal(cm,axis1=-2,axis2=-1)[...,1:4]
    return np.stack((diag,cm.sum(-1)[...,1:4],cm.sum(-2)[...,1:4]),axis=-1)
def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
def scores(t):
    tp,true,pred=np.moveaxis(t,-1,0)
    f=np.where(true>0,ratio(200*tp,true+pred),np.nan)
    # pooled per seed then mean of seeds
    return f.mean(-1).mean(-1),np.stack([ratio(100*tp,pred),ratio(100*tp,true),f],-1).mean(-3)
def contrasts(z):
    g=z[...,2,:]-z[...,1,:]
    return np.concatenate([g,g[...,1:]-g[...,0:1],(g[...,3]-g[...,2])[...,None],
                           (g[...,2]-g[...,1])[...,None]],-1)
def clean(x):
    if isinstance(x,(list,np.ndarray)):return [clean(v) for v in x]
    return float(x) if np.isfinite(x) else None
def paired_report(records,sites):
    packed=defaultdict(dict)
    for pid,counts in records:
        for domain,cm in counts.items():
            if not cm[0,0,0].sum():continue
            m=triplet(cm)
            packed[domain][pid]=packed[domain].get(pid,0)+m
    reports={};joint=[]
    for dom,u in packed.items():
        a=np.stack(list(u.values()))
        z,perclass=scores(a.sum(0))
        reports[dom]=dict(n_sites=len(u),macro_pct=clean(z),class_PRF_pct=clean(perclass))
    for dom in MAIN:
        joint.append(packed.get(dom,{}))
    # Same location weights for both primary domains, all arms, dates, methods and seeds.
    ids=[i for i in sites if any(i in d for d in joint)]
    if not ids:return dict(domains=reports,gate="NO_SUPPORT")
    shape=(3,4,3,3,3)
    mat=np.array([[d.get(i,np.zeros(shape,dtype=np.int64)) for d in joint] for i in ids],dtype=float)
    theta=contrasts(scores(mat.sum(0))[0])
    rng=np.random.default_rng(CONFIG["rng"])
    w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=CONFIG["bootstrap"])
    z=(w@mat.reshape(len(ids),-1)).reshape(len(w),2,*shape)
    draws=contrasts(scores(z)[0])
    valid=np.isfinite(draws).all((1,2))
    enough=min(map(len,joint))>=CONFIG["min_sites"] and valid.sum()>=CONFIG["min_draws"] and np.isfinite(theta).all()
    radius=float(np.percentile(abs(draws[valid]-theta).max((1,2)),95)) if enough else None
    summary=[]
    for j,dom in enumerate(MAIN):
        for k,name in enumerate(TERMS):
            t=theta[j,k]
            tol=CONFIG["G_pp" if k<4 else "D_pp"]
            ci=np.percentile(draws[valid,j,k],[2.5,97.5]) if enough else None
            summary.append(dict(domain=dom,contrast=name,pp=clean(t),tolerance=tol,
                percentile95=clean(ci) if enough else None,simultaneous95=[t-radius,t+radius] if enough else None,
                point_inside=bool(abs(t)<=tol),interval_inside=bool(enough and abs(t)+radius<=tol)))
    verdict=("INSUFFICIENT_SUPPORT" if not enough else "STOP_POINT_OUTSIDE" if not all(i["point_inside"] for i in summary)
             else "PILOT_INSIDE" if all(i["interval_inside"] for i in summary) else "INCONCLUSIVE")
    return dict(domains=reports,terms=summary,n_joint=len(ids),n_valid=int(valid.sum()),gate=verdict,
                order=["S0","S","C"],methods=METHOD,classes=[1,2,3],bootstrap=5000,original_grid_gate="FAIL")
