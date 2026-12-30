"""Frozen candidate replay; no STAC search and no segmentation models."""
from collections import defaultdict,Counter
from a16_io import *

def stamp(c):
    return re.search(r"_(\d{8}T\d{6})_",c["product_uri"])[1]
def group(c):
    return (*key(c),c["platform"],str(c["relative_orbit"]),stamp(c))
def op(c):return "|".join((*group(c),c["processing_baseline"]))
def tile(c):return c["item_id"].split("_")[1]
def version(c):return tuple(map(int,c["processing_baseline"].split(".")))
def ordered(v):
    # Never mix baselines or choose a tile by cloud fraction.
    by=defaultdict(list)
    for i in v:by[version(i)].append(i)
    def rank(pb):return (any(i["D_s_count"]==16384 for i in by[pb]),pb)
    chosen=by[max(by,key=rank)]
    distinct={}
    for i in sorted(chosen,key=lambda r:(-r["D_s_count"],r["item_id"])):
        distinct.setdefault(tile(i),i)
    return sorted(distinct.values(),key=lambda i:(i["D_s_count"]!=16384,tile(i),i["item_id"]))
def mosaic(blocks):
    # One donor per pixel for SCL AND all requested bands.
    out=np.zeros_like(blocks[0][0])
    owner=np.full(blocks[0][1].shape,-1,np.int16)
    for j,(a,m) in enumerate(blocks):
        take=(owner<0)&m
        out[...,take]=a[...,take]
        owner[take]=j
    return out,owner
def binof(n,d):
    if not d:return "no_scl"
    return next((b for t,b in [(50,"50_100"),(20,"20_50"),(5,"5_20")] if n*100>=d*t),"lt_5")
def combined(v,meter):
    c=dict(v[0])
    if len(v)==1 or c["D_s_count"]==16384:return c
    # In this pilot every multi-tile group has a full tile. Handle the generic case too.
    blocks=[]
    for t in v:
        g=grid(t)
        s,valid=warp(source(meter,t,"SCL",128,"re_crop",tag(t)),g,affine(g))
        blocks.append((s,valid&(s>=2)&(s<=11)))
    s,owner=mosaic(blocks)
    n=int(np.isin(s,[3,8,9,10]).sum())
    den=int((owner>=0).sum())
    c.update(D_s_count=den,q_num=n,q_den=den,q=n/den if den else None,bin=binof(n,den),
             owner=owner,donors=v)
    return c
def daypick(v):return min(v,key=lambda c:(-c["D_s_count"],c["date"],c["item_id"]))
def rank(c):
    date=dt.date.fromisoformat(c["date"][:10])
    anchor=dt.date(date.year+(date.month==12),1+3*SEAS.index(c["season"]),15)
    return abs((date-anchor).days),-c["D_s_count"],c["date"],c["item_id"]
def fallback(fetch,validate):
    for year in (2020,2019,2021):
        groupdays=defaultdict(list)
        for c in fetch(year):
            if c.get("read_error") or c.get("bin")=="error":raise RuntimeError("pending")
            groupdays[c["date"][:10]].append(c)
        for c in sorted(map(daypick,groupdays.values()),key=rank):
            if c["D_s_count"]*100<95*16384 or c["q_num"]*100<5*c["D_s_count"]:continue
            if validate(c):return c
    return None

def replay(meter=None):
    groups=defaultdict(list)
    for c in candidates().values():groups[group(c)].append(c)
    mapping=[]
    reps=defaultdict(list)
    for k,v in groups.items():
        order=ordered(v)
        c=combined(order,meter)
        reps[key(c)].append(c)
        mapping.append(dict(patch_id=k[0],season=k[1],overpass_key=op(c),utc_day=c["date"][:10],
                            all_items=sorted(t["item_id"] for t in v),distinct_tiles=len(set(map(tile,v))),
                            ordered_items=[t["item_id"] for t in order],primary=c["item_id"],
                            pb=c["processing_baseline"],D_s_count=c["D_s_count"],q=c["q"],bin=c["bin"],
                            mode="mosaic" if "owner" in c else "single"))
    dayids=set()
    for v in reps.values():
        days=defaultdict(list)
        for i in v:days[i["date"][:10]].append(i)
        dayids.update(daypick(t)["item_id"] for t in days.values())
    before={key(r):r for r in rows(OLD/"selection.csv")}
    changes=[]
    selected=set()
    targets=[]
    for r in newsel():
        k=key(r)
        # Only frozen 2020 was queried. Do not present unqueried years as empty.
        def frozen(y):
            check(y==2020,"unqueried fallback year")
            return reps[k]
        c=fallback(frozen,lambda _:True)
        check(c and c["item_id"]==r["item_id"] and c["bin"]==r["bin"],"selection drift "+tag(r))
        selected.add(c["item_id"])
        old=before[k]
        if old["item_id"]!=c["item_id"]:
            why=["fixed_tile_before_SCL"]
            if old["date"][:10]!=c["date"][:10]:why.append("cross_day_after_reselection")
            elif group(item(old))!=group(c):why.append("different_pass_same_day")
            if old["bin"]!=r["bin"]:why.append("bin_change")
            changes.append(dict(patch_id=k[0],season=k[1],old_date=old["date"][:10],new_date=r["date"][:10],
                old_timestamp=old["date"],new_timestamp=r["date"],old_overpass_key=op(item(old)),new_overpass_key=op(c),
                old_bin=old["bin"],new_bin=r["bin"],old_item_id=old["item_id"],new_item_id=c["item_id"],
                change_reason="+".join(why)))
        with np.load(target(r),allow_pickle=False) as z:
            valid=z["O_target"]
            ds=z["D_s"]
            n=int((valid&ds).sum())
            check(n*100>=95*16384 and str(z["item_id"])==c["item_id"] and
                  np.isin(z["SCL"],[3,8,9,10]).sum()==c["q_num"],"target mismatch")
            r.update(parent_run_id=A15,source_sha256=sha(target(r)),run_id=RID,ten_band_valid_count=int(valid.sum()),
                     intersection_count=n,intersection_frac=n/16384,parent_target_path=r.pop("target_path"),
                     target_path=target(r).relative_to(PRE).as_posix())
        targets.append(r)
    for row in mapping:
        row.update(utc_representative=row["primary"] in dayids,selected=row["primary"] in selected)
    check(len(mapping)==4192 and sum(i["distinct_tiles"]>1 for i in mapping)==1448 and
          sum(i["selected"] for i in mapping)==148 and len(changes)==42,"mapping")
    check({key(i) for i in changes if i["old_date"]!=i["new_date"]}=={("86180","MAM")} and
          {key(i) for i in changes if i["old_bin"]!=i["new_bin"]}=={("91420","JJA"),("45664","DJF")},"changes")
    return targets,mapping,changes,reps

def stats(vals):
    check(len(vals)>0,"empty band")
    return dict(n_valid=len(vals),min=float(vals.min()),max=float(vals.max()),neg_rate=float((vals<0).mean()),
                gt1_rate=float((vals>1).mean()),percentiles_0_1_5_25_50_75_95_99_100=np.percentile(vals,[0,1,5,25,50,75,95,99,100]))
def radiometry(src):
    a,m=src
    pos=np.argwhere(a!=m["nodata"])
    check(len(pos),"no DN")
    y,x=pos[len(pos)//2]
    dn=int(a[y,x])
    got=float(physical(a,m)[y,x])
    want=dn/10000-.1
    check(abs(got-want)<1e-6,"DN conversion")
    return dict(meta=m,window_row=int(y),window_col=int(x),dn=dn,physical=got,independent=want,
                formula="float32(DN)*float32(scale)+float32(offset), nodata excluded")
def reread(c,meter):
    g=grid(c)
    bands=[];audit=[];statsrows=[]
    for band in TEN:
        blocks=[]
        for j,t in enumerate(c.get("donors",[c])):
            src=source(meter,t,band,128,"re_crop",tag(c),6)
            v,o=warp(src,g,affine(g))
            if "owner" in c:o &= c["owner"]==j
            blocks.append((v,o))
            if src is not None and o.any() and band in ("B2","B4","B8","B11"):
                audit.append(dict(item_id=t["item_id"],slot=tag(c),**radiometry(src)))
        v,owner=mosaic(blocks)
        o=owner>=0
        statsrows.append(dict(slot=tag(c),band=band,**stats(v[o])))
        bands.append((v,o))
    rho=np.stack([x[0] for x in bands],-1)
    valid=np.logical_and.reduce([x[1] for x in bands])
    with np.load(target(c)) as z:
        check(np.array_equal(valid,z["O_target"]) and
              np.allclose(np.clip(rho[valid],0,1),z["rho"][valid],atol=1e-6,rtol=0),"re-read differs "+tag(c))
    return stats(rho[valid]),audit,statsrows

def main():
    guard()
    with Meter() as meter:
        targets,mapping,changes,_=replay(meter)
    changed=set(map(key,changes))
    pack=[save("changed_slots.csv",changes),save("overpass_all_mapping.csv",mapping)]
    packet("mapping",pack)
    audit=[];per=[]
    with Meter() as meter:
        for r in targets:
            guard()
            if key(r) in changed:
                st,checks,detail=reread(item(r),meter)
                audit.extend(checks);per.extend(detail)
                for field in ("min","max","neg_rate","gt1_rate"):r["preclip_"+field]=st[field]
                p=save("checks/"+tag(r)+".json",dict(slot=r,bands=detail,dn=checks))
                packet("recrop_"+tag(r),[p])
            else:
                reuse(r,target(r))
            check(all(str(r["preclip_"+f]) for f in ("min","max","neg_rate","gt1_rate")),"preclip missing")
    check(len(set(r["slot"] for r in audit))>=3 and len(per)==420,"audit coverage")
    recheck={key(i):i for i in rows(PRE/"overpass_recheck.csv")}
    fields=("ten_band_valid_count","intersection_count","intersection_frac","preclip_min","preclip_max",
            "preclip_neg_rate","preclip_gt1_rate","source_sha256","parent_run_id","run_id")
    for r in targets:recheck[key(r)].update({k:r[k] for k in fields})
    packet("engine",[save("selection.csv",targets),save("overpass_recheck.csv",list(recheck.values())),
            save("radiometry_dn_check.json",audit),save("preclip_by_band.csv",per)])

def selftest():
    base=dict(item(next(iter(newsel()))),D_s_count=16384,q_num=9000)
    p=dict(base,processing_baseline="04.00")
    part=dict(base,D_s_count=1000)
    check(ordered([part,p,base])==[base] and ordered([p,part])==[p],"PB/tile")
    check(daypick([part,base])==base,"day coverage")
    other=dict(base,relative_orbit="999",date=base["date"][:10]+"T23:59:59Z",D_s_count=16300)
    check(fallback(lambda y:[other,base],lambda _:True)==base,"same UTC day, two passes")
    check(fallback(lambda y:[],lambda _:True) is None,"no eligible year")
    # Two adjacent tiles with overlapping valid pixels, actual selection branch.
    fake=dict(base,item_id="S2A_T01ABC_20200101T000000_L2A",D_s_count=10000)
    second=dict(fake,item_id="S2A_T01ABD_20200101T000000_L2A")
    check(len(ordered([fake,second,fake]))==2,"distinct tiles")
    yy=np.indices((128,128))[1]
    masks=[yy<80,yy>=48]
    bands=[np.full((10,128,128),k,dtype=np.float32) for k in (1,2)]
    stack,owner=mosaic(list(zip(bands,masks)))
    check((owner>=0).all() and (stack[:,:,:80]==1).all() and (stack[:,:,80:]==2).all(),"first donor overlap")
    a=np.array([[1,2],[3,4]])
    m=a<=2
    v,o=mosaic([(a,m),(a+10,~m)])
    check(v.tolist()==[[1,2],[13,14]] and o.tolist()==[[0,0],[1,1]],"mosaic")
    for year in [2019,2021]:
        calls=[]
        def fetch(y):
            calls.append(y)
            return [dict(base,search_year=y,date=str(y)+base["date"][4:])] if y==year else []
        check(fallback(fetch,lambda _:True)["search_year"]==year and calls==[2020,2019,2021][:len(calls)],"fallback")
    try:fallback(lambda _:[dict(base,read_error=True)],lambda _:True)
    except RuntimeError:pass
    else:raise AssertionError("error skipped")
    check([binof(n,100) for n in (4,5,20,50)]==["lt_5","5_20","20_50","50_100"],"bins")
    radiometry((np.array([[0,2000]],np.uint16),dict(band="B4",scale=.0001,offset=-.1,nodata=0)))
    r,m,c,_=replay()
    print("engineering PASS",len(r),len(m),len(c))
if __name__=="__main__":
    selftest() if "--selftest" in sys.argv else main()
