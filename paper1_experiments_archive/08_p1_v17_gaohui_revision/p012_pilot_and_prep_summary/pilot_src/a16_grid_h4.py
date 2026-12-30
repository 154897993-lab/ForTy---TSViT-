"""A16 static registration diagnostics. No segmentation labels or scores."""
from collections import defaultdict
from a16_io import *
from a16_engineering import replay, daypick

WEAK=set("20417 129850 99913 129014 197377 91464 125927 16370".split())
H=("H0","H1_round","H4a","H4b")
CH=("B2","B3","B4","B8")
def transforms(g):
    a=affine(g)
    b=a.copy()
    for j in (2,5):b[j]=10*round(a[j]/10)
    return dict(zip(H,(a,b,a[:5]+[a[5]+5],b[:5]+[b[5]+5])))
def within(v):return bool(np.all(np.abs(v)<=.5+1e-9))
def cross(c):return tilezone(c)!=grid(c)["zone"]
def tilezone(c):return int(c["item_id"].split("_")[1][1:3])
def control_plan():
    _,_,_,reps=replay()
    dates={(r["patch_id"],r["date"][:10]) for r in newsel()}
    first=load(PRE/"grid_hypothesis_controls.json")
    plan=[item(r) for r in first]
    used={(str(c["patch_id"]),c["date"][:10]) for c in plan}
    check(len(plan)==len(used)==74 and not used&dates,"control leakage")
    more=defaultdict(list)
    for k,v in reps.items():
        for c in v:
            pid=k[0];date=c["date"][:10]
            if pid in WEAK and (pid,date) not in dates|used:
                more[pid,date].append(c)
    for pid in sorted(WEAK):
        choices=[daypick(v) for (p,t),v in sorted(more.items()) if p==pid]
        good=[c for c in choices if c["D_s_count"]*100>=95*16384 and c["q"] is not None and c["q"]<.05]
        plan.extend(good[:4])  # two original + up to four supplements, no outcome-dependent early stop
    return plan

def hp(a,m):
    valid=m.copy()
    others=np.zeros_like(a)
    for axis in (0,1):
        for delta in (-2,2):
            valid &= np.roll(m,delta,axis)
            others+=np.roll(a,delta,axis)
    z=np.where(valid,np.clip(a-others/4,-.05,.05),0)
    z[:2]=z[-2:]=0
    z[:,:2]=z[:,-2:]=0
    return z,valid
F=np.fft.fftfreq(128)
RAD=np.hypot(F[:,None],F)
BP=(RAD>.035)&(RAD<=.36)
def peak(a,bfft,refine=True):
    c=(bfft*np.fft.fft2(a,axes=(0,1)).conj()).sum(2)
    c=c/np.maximum(abs(c),1e-15)*BP
    corr=np.fft.ifft2(c).real
    i,j=np.unravel_index(corr.argmax(),corr.shape)
    ys=(np.arange(128)-i+64)%128-64
    xs=(np.arange(128)-j+64)%128-64
    side=(abs(ys[:,None])>4)|(abs(xs)>4)
    v=corr[side]
    psr=float((corr[i,j]-v.mean())/max(v.std(),1e-12))
    if not refine:return psr
    y2,x2=np.unravel_index(np.where(side,corr,-np.inf).argmax(),corr.shape)
    off=np.arange(-12,13)
    def matrix(k):return np.exp(2j*np.pi*(k+off[:,None]/20)*F)
    fine=(matrix(i)@c@matrix(j).T).real/(128**2)
    iy,ix=np.unravel_index(fine.argmax(),fine.shape)
    def tick(k,z):return int((int(k)*20+int(off[z])+1280)%2560-1280)
    return dict(dx=tick(j,ix)/20,dy=tick(i,iy)/20,psr=psr,peak_int=corr[i,j],peak_sub=fine[iy,ix],
                alt_peak=corr[y2,x2],alt_dx=tick(x2,12)/20,alt_dy=tick(y2,12)/20)
def measure(x,y,obs,clear):
    a,ma=hp(x,obs)
    b,mb=hp(y,np.broadcast_to(clear[...,None],y.shape))
    n=int(mb[:,:,0].sum())
    usable=(ma.sum((0,1))>=16)&(mb.sum((0,1))>=16)
    if not usable.any():
        return dict(n5=n,dx=None,dy=None,reliable=False,passes=False,reason="insufficient_texture")
    a=a[:,:,usable]
    ft=np.fft.fft2(b[:,:,usable],axes=(0,1))
    z=peak(a,ft)
    alt=[peak(np.rot90(a if i<4 else np.flipud(a),i%4),ft,False) for i in range(1,8)]
    reliable=n>=256 and z["psr"]>=max(8,1.5*max(alt))
    return dict(z,n5=n,other_psr_max=max(alt),other_psr_1_to_7=alt,reliable=reliable,
                passes=reliable and within([z["dx"],z["dy"]]),reason="ok" if reliable else "weak")

def info(c):
    return dict(patch_id=str(c["patch_id"]),season=c["season"],utc_date=c["date"][:10],
                item_id=c["item_id"],crs=grid(c)["crs"],lat=grid(c)["lat"],
                lon=grid(c)["lon"],crosszone=cross(c),q=c["q"])
def prior():
    return {(r["patch_id"],r["item_id"]):r for r in rows(PRE/"grid_hypothesis_observations.csv")
            if r["family"]=="H0" and r["reliable"]=="True"}
def evaluate(c,src,original,baseline):
    pid=str(c["patch_id"]);g=grid(c)
    with np.load(OLD/"s0"/(pid+".npz")) as s:
        i=SEAS.index(c["season"])
        x=s["rho"][i][...,[0,1,2,6]]
        obs=s["O"][i][...,[0,1,2,6]]
    arrays={"s0_rho4":x,"s0_obs4":obs}
    out=[]
    for name,tr in transforms(g).items():
        raw=[warp(src[k],g,tr) for k in CH]
        scl,valid=warp(src["SCL"],g,tr)
        clear=valid&np.isin(scl,[4,5,6])&np.logical_and.reduce([z[1] for z in raw])
        y=np.clip(np.stack([z[0] for z in raw],-1),0,1)
        arrays[name+"_clear"]=clear
        arrays[name+"_rho4"]=y
        out.append(dict(info(c),control_set="original" if original else "supplement",
                        prior65=(pid,c["item_id"]) in baseline,hypothesis=name,affine=tr,
                        **measure(x,y,obs,clear)))
    if cross(c):
        # Same native read, second subwindow (20px margin vs 24); never resample a warped output.
        wide={k:crop_inner(v,4) for k,v in src.items()}
        tr=transforms(g)["H4b"]
        raw=[warp(wide[k],g,tr) for k in CH]
        scl,valid=warp(wide["SCL"],g,tr)
        clear=valid&np.isin(scl,[4,5,6])&np.logical_and.reduce([z[1] for z in raw])
        y=np.clip(np.stack([z[0] for z in raw],-1),0,1)
        arrays["src_clear"]=clear
        arrays["src_rho4"]=y
        out.append(dict(out[-1],**dict(measure(x,y,obs,clear),hypothesis="H4b_src_crs_crop",
                        trim_native_px=4,mask_equal=np.array_equal(clear,arrays["H4b_clear"]),
                        max_delta=float(abs(y-arrays["H4b_rho4"]).max()))))
    return arrays,out
def crop_inner(src,pad):
    from affine import Affine
    raw,m=src
    tr=Affine(*m["transform"])*Affine.translation(pad,pad)
    return raw[pad:-pad,pad:-pad],dict(m,transform=list(tr)[:6])
def summarize(obs,ids):
    table=[];sites=[]
    for h in H+("H4b_src_crs_crop",):
        data=[r for r in obs if r["hypothesis"]==h]
        for sample in ("original","supplemented"):
            points=[]
            for pid in ids:
                rr=[r for r in data if r["patch_id"]==pid and (sample=="supplemented" or r["control_set"]=="original")]
                if not rr:continue
                # retain original reliable days first; supplement only missing support
                good=[r for r in rr if r["reliable"]][:2]
                xy=np.array([[r["dx"],r["dy"]] for r in good])
                both=len(good)==2
                v=np.median(xy,0) if both else [None,None]
                p=dict(patch_id=pid,hypothesis=h,sample=sample,n_tried=len(rr),n_good=len(good),
                       days=[r["utc_date"] for r in good],lat=rr[0]["lat"],crosszone=rr[0]["crosszone"],
                       dx=v[0],dy=v[1],both=both,daily_pass=both and within(xy),
                       median_pass=both and within(v))
                sites.append(p);points.append(p)
            for scope,subset in (("all",points),("north",[p for p in points if p["lat"]>=0]),
                                 ("south",[p for p in points if p["lat"]<0]),
                                 ("crosszone",[p for p in points if p["crosszone"]])):
                if not subset:continue
                good=[p for p in subset if p["both"]]
                nd=sum(p["daily_pass"] for p in good)
                nm=sum(p["median_pass"] for p in good)
                row=dict(sample=sample,hypothesis=h,scope=scope,n=len(subset),double_reliable=len(good),
                         daily_pass=nd,median_pass=nm,daily_rate=nd/len(subset),median_rate=nm/len(subset),
                         daily_given_double=nd/len(good) if good else None,median_given_double=nm/len(good) if good else None)
                for axis in ("dx","dy"):
                    vs=[p[axis] for p in good]
                    row[axis+"_median"]=float(np.median(vs)) if vs else None
                    for k in (90,95,100):
                        row[axis+"_abs_p"+str(k)]=float(np.percentile(np.abs(vs),k)) if vs else None
                row["threshold_pass"]=bool(good and row["daily_rate"]>=.95 and
                    max(abs(row["dx_median"]),abs(row["dy_median"]))<=.1+1e-9)
                table.append(row)
    return table,sites
def selftest():
    rng=np.random.default_rng(13)
    x=rng.normal(0,.006,(128,128,4))
    o=np.ones_like(x,bool)
    z=measure(x,np.roll(x,(3,2),(0,1)),o,o[:,:,0])
    check(z["reliable"] and (z["dx"],z["dy"])==(2,3),"sign")
    spec=np.fft.fft2(x,axes=(0,1))
    y=spec*np.exp(-2j*np.pi*(.5*F[:,None]-.25*F))[...,None]
    z=peak(x,y)
    check((z["dx"],z["dy"])==(-.25,.5) and within([.5000000000000001,-.5]) and not within([.525,0]),"ticks")
    check(not measure(x,x,o,np.zeros((128,128),bool))["reliable"],"empty")
    plan=control_plan()
    check(len(prior())==65 and len(plan)>=74,"prior")
    for c in plan:
        t=transforms(grid(c))
        for a,b in [("H0","H4a"),("H1_round","H4b")]:
            check(t[a][:5]==t[b][:5] and abs((t[b][5]-t[a][5])/10-.5)<1e-9,"known point")
    print("grid PASS controls",len(plan),"cross",len({key(c)[0] for c in plan if cross(c)}))

def main():
    guard()
    plan=control_plan()
    base=prior()
    manifest=[];obs=[]
    packet("control_plan",[save("control_plan.json",[info(c) for c in plan])])
    with Meter() as meter:
        for j,c in enumerate(plan):
            guard()
            stem=f"grid/{j:03}"
            src={k:source(meter,c,k,128,"grid_control",tag(c)+"_"+c["date"][:10],24) for k in CH+("SCL",)}
            check(all(v is not None for v in src.values()),"source window missing")
            arrays,rr=evaluate(c,src,j<74,base)
            arrays.update({k:v[0] for k,v in src.items()})
            arrays["source_meta"]=np.asarray(dumps({k:v[1] for k,v in src.items()}))
            p=save(stem+".npz",arrays)
            manifest.append(dict(info(c),file=p.relative_to(W).as_posix(),sha256=sha(p),original=j<74))
            obs.extend(rr)
            packet("grid_"+str(j),[p,save(stem+".json",rr)])
    ids=sorted(set(r["patch_id"] for r in obs))
    check(len(ids)==37,"sites")
    audit,sites=summarize(obs,ids)
    by=defaultdict(dict)
    for r in obs:
        if r["prior65"] and r["hypothesis"] in H:
            by[r["patch_id"],r["item_id"]][r["hypothesis"]]=r
    check(len(by)==65 and all(len(x)==4 for x in by.values()),"prior65 lost")
    matched=[]
    for k,rs in by.items():
        for h,r in rs.items():
            matched.append(dict(r,old_dx=base[k]["dx"],old_dy=base[k]["dy"],
                                all_four_reliable=all(x["reliable"] for x in rs.values())))
    strict=[]
    for h in H:
        for scope in ("prior65","prior65_all_four_reliable"):
            rs=[r for r in matched if r["hypothesis"]==h and
                (scope=="prior65" or r["all_four_reliable"])]
            ok=[r for r in rs if r["reliable"]]
            st=dict(scope=scope,hypothesis=h,n=len(rs),reliable=len(ok),
                    passed=sum(r["passes"] for r in rs),sites=len(set(r["patch_id"] for r in rs)))
            for axis in ("dx","dy"):
                if ok:
                    st[axis+"_median"]=float(np.median([r[axis] for r in ok]))
                    st[axis+"_delta_vs_old_H0"]=float(np.median([r[axis]-float(r["old_"+axis]) for r in ok]))
            strict.append(st)
    packet("grid_summary",[save("grid_h4_audit.csv",audit),save("grid_h4_sites.csv",sites),
            save("grid_h4_prior65_summary.csv",strict),
            save("grid_h4_observations.csv",obs),save("grid_h4_prior65.csv",matched),
            save("grid_h4_crosszone_and_77472.csv",[r for r in obs if r["crosszone"] or r["patch_id"]=="77472"]),
            save("grid_h4_control_windows_manifest.json",manifest)])
if __name__=="__main__":
    selftest() if "--selftest" in sys.argv else main()
