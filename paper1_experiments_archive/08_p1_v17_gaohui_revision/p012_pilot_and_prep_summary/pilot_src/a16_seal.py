"""Offline verification, remote final audit and Windows verified restoration."""
from a16_io import *
import a16_engineering as eng
import a16_grid_h4 as gh
import a16_ocm_6branch as oc
import shutil, collections

EXPECTED={A1:"1e28894c6f40456cc49325d2f4c10861c2113293ddaef8f1500adca25b3a4e0a",
          A15:"1fa2d01c672e9348577b527f672011e2e9da89b933cfa84899253da5fc705d47"}
def verify_tree(base,sums):
    names=set()
    for line in sums.read_text("utf8").splitlines():
        h,rel=line.split("  ",1)
        p=base/rel
        check(p.resolve().is_relative_to(base.resolve()) and rel not in names and sha(p)==h,"checksum "+rel)
        names.add(rel)
    return len(names)
def parents():
    for ident,p,n in [(A1,OLD,219),(A15,PRE,173)]:
        sums=p/"SHA256SUMS"
        check(sha(sums)==EXPECTED[ident],"parent sums drift "+ident)
        base=ROOT if REMOTE else p.parents[2]
        check(verify_tree(base,sums)==n,"parent coverage")
    print("parent hashes PASS 219+173")
def offline_masks():
    m={key(x):x for x in rows(PRE/"mask_agreement.csv")}
    totals=np.zeros(4,dtype=np.int64)
    for r in newsel():
        with np.load(target(r)) as z:
            p=z["OCM"]
            v=oc.metric(p,p,z["SCL"],z["D_s"]&z["OCM_valid"])
            values=[v[k] for k in ("tp","fp","fn","tn")]
            check(values==[int(m[key(r)][k]) for k in ("tp","fp","fn","tn")],"2x2")
            totals+=values
    check(list(totals)==[1645129,165041,359922,254740],"mask totals")
def regression():
    p=rows(PRE/"grid_hypothesis_observations.csv")
    for h,count in [("H0_UTM_center_boundary",22),("H1_UTM_native_round",21),("H1_UTM_native_floor",7)]:
        groups=collections.defaultdict(list)
        for r in p:
            if r["hypothesis"]==h and r["reliable"]=="True":
                groups[r["patch_id"]].append([float(r["dx"]),float(r["dy"])])
        check(sum(gh.within(np.median(v,0)) for v in groups.values())==count,"half-pixel regression")
    # Run native NumPy phase implementation on an actual A15 target without opening any label array.
    r=next(i for i in newsel() if tag(i)=="28420_SON")
    with np.load(target(r)) as t,np.load(OLD/"s0/28420.npz") as s:
        y=t["rho"][...,[0,1,2,6]]
        m=t["O_target"]&t["OCM_valid"]&(t["OCM"]==0)&np.isin(t["SCL"],[4,5,6])&s["O"][3].all(2)
        x=s["rho"][3][...,[0,1,2,6]]
        v=gh.measure(x,y,s["O"][3][...,[0,1,2,6]],m)
        check(v["reliable"] and abs(v["dx"]+.2)<.051 and abs(v["dy"]+.55)<.051,"real phase regression")
        print("A15 28420 SON dx/dy",v["dx"],v["dy"])
    fake=[dict(patch_id=str(i),hypothesis="H4b",lat=i-1,crosszone=False,control_set="original",
               utc_date=str(j),dx=.5+1e-15,dy=0,reliable=i==0 or j==0) for i in range(2) for j in range(2)]
    a,_=gh.summarize(fake,["0","1"])
    check(a[0]["n"]==2 and a[0]["daily_rate"]==.5,"weak denominator")
    b=oc.bench_summary([dict(size=n,slot=i,bytes=n,requests=1,gets=1,seconds=1,peak_rss_kib=1,
                            extra_tile_read=False) for i in range(12) for n in oc.SIZES])
    check(b["512"]["ratio"]==4 and b["128"]["estimated_80592_requests"]==80592,"benchmark")
def selftest():
    parents()
    offline_masks()
    eng.selftest()
    gh.selftest()
    oc.selftest()
    regression()
    print("A16 OFFLINE SELFTEST PASS; no network/GPU claims")

def init():
    guard()
    parents()
    import rasterio,pyproj,torch,requests
    lock=oc.model_lock()
    # Remote synthetic projection verifies the sign of the affine without any COG.
    yy,xx=np.indices((180,180))
    g=dict(center_easting=500000.,center_northing=3000000.,crs="EPSG:32631")
    native=dict(band="B2",crs=g["crs"],transform=affine(g,180),scale=.0001,offset=-.1,nodata=0)
    raw=(yy*100+1000).astype("uint16")
    y0,_=warp((raw,native),g,affine(g))
    y4,_=warp((raw,native),g,gh.transforms(g)["H4b"])
    check(np.allclose(y4-y0,-.005,atol=1e-6),"affine sign")
    scripts=sorted((ROOT/"src").glob("a16_*.py"))+[ROOT/"src/run_a16.sh"]
    cfg=dict(run_id=RID,parents=EXPECTED,python=sys.version,torch=str(torch.__version__),rasterio=rasterio.__version__,
             proj=pyproj.__version__,numpy=np.__version__,source={p.name:sha(p) for p in scripts},
             seed=oc.SEED,control_max=6,psr_min=8,ratio=1.5,within=.5,affine_test=True)
    if (W/"config.json").exists():check(load(W/"config.json")==cfg,"run config drift")
    log=RUN/"logs/selftest.log"
    check(log.exists() and "A16 OFFLINE SELFTEST PASS" in log.read_text("utf8"),"selftest missing")
    packet("init",[save("config.json",cfg),save("runtime.json",lock),
                   save("selftest.log",log.read_bytes()),*scripts])
def cost():
    events=list(map(json.loads,(W/"http_events.jsonl").read_text("utf8").splitlines()))
    keys=set("run_id attempt step slot_or_control item_id band method status range_req content_range bytes_sent content_length etag_or_version retry_count final_error cache_status elapsed_s".split())
    check(all(keys<=r.keys() and r["run_id"]==RID for r in events),"event schema")
    groups={}
    for step in ("reuse","re_crop","grid_control","ocm_context","cold_bench"):
        ev=[r for r in events if r["step"]==step]
        check(ev,"missing "+step)
        failed=[r for r in ev if r["final_error"]]
        groups[step]=dict(events=len(ev),requests=sum(r["method"]!="LOCAL" for r in ev),
             bytes=sum(r["bytes_sent"] for r in ev),retry_attempts=sum(r["attempt"]>1 for r in ev),
             failures=len(failed),request_seconds=sum(r["elapsed_s"] for r in ev))
    return groups
def seal():
    guard()
    parents()
    grid=rows(W/"grid_h4_audit.csv")
    ocm=rows(W/"ocm_6branch.csv")
    bench=load(W/"ocm_cold_io_bench.json")
    audit=cost()
    check(len(rows(W/"selection.csv"))==148 and len(rows(W/"changed_slots.csv"))==42 and
          len(rows(W/"overpass_all_mapping.csv"))==4192 and len(rows(W/"preclip_by_band.csv"))==420,"engineering")
    check(len(ocm)==6*len(oc.sample()[0]) and len(bench["records"])==36,"OCM coverage")
    check(all(int(r["tp"])+int(r["fp"])+int(r["fn"])+int(r["tn"])==int(r["n"]) for r in ocm),"mask closure")
    for r in load(W/"grid_h4_control_windows_manifest.json"):
        check(sha(W/r["file"])==r["sha256"],"control hash")
    core=next(r for r in grid if r["sample"]=="supplemented" and r["scope"]=="all" and r["hypothesis"]=="H4b")
    check(int(core["n"])==37,"denominator")
    mismatches=sum(int(r["batch_diff"]) for r in ocm)
    scl=sum(int(r["scl_mismatch"]) for r in ocm if r["branch"]=="raw256")
    delta=max(float(r["center_max_delta"]) for r in ocm)
    neg=load(W/"ocm_negative_probe.json")
    passed=not any(v["failures"] for v in audit.values()) and not mismatches and not scl and delta<=1e-6
    passed=passed and neg["trace_status"]=="observed"
    text=["# A-1.6 微测回执",RID,"仅工程验证，未读取分割成绩。全量 NO_GO，独立泛化与预算尚待核验。",
          "分支、合成平移与远端仿射方向测试 PASS，明细见 selftest.log 与 config.json。",
          "账本、分支和一致性检查 "+("PASS" if passed else "REVIEW")+
          f"。批次差异 {mismatches} 像元，中心 SCL 差异 {scl}，中心最大反射率差 {delta}。",
          "负值与 nodata 探针 "+neg["trace_status"]+"，需对照 ocm_runtime.json 源码与中心输入，不以类别 0 推断有效性。",
          "H4b 主门槛（含补采） "+core["threshold_pass"]+"。每点原日期优先，补采只替弱峰，不替超限。",
          "## H4b 全分母与双可靠条件分母"]
    for r in grid:
        if r["hypothesis"] not in ("H4b","H4b_src_crs_crop"):continue
        text.append("{hypothesis} {sample} {scope} 双日 {daily_pass}/{n}，地点中位 {median_pass}/{n}，双可靠子集对应 {daily_pass}/{double_reliable} 与 {median_pass}/{double_reliable}，dx/dy 中位 {dx_median}/{dy_median}。".format(**r))
    text+=["## 未裁剪三种尺度","下列为槽等权，SCL 非独立真值。"]
    for group in ("extreme","control"):
        for n in oc.SIZES:
            rs=[r for r in ocm if r["branch"]==f"raw{n}" and r["stratum"]==group]
            means={k:float(np.mean([float(r[k]) for r in rs if r[k]])) for k in
                   ("cloud_shadow","thick","thin","shadow","changed_vs_raw128","changed_vs_raw512","context_missing")}
            text.append(f"{group} n={len(rs)} raw{n} "+dumps(means))
    text+=["## 冷读与分账","按每档 4 槽平衡情景估算 80592 槽，只含选中光学窗口。单价未知，金额 NA。费用按实际请求、GB 与实例小时分别计价。",
           dumps(bench["summary"]),dumps(audit),
           "本次复用 106 槽，重读 42 槽。86180/MAM 换日，91420/JJA 和 45664/DJF 换档。原包不修改。",
           "verified_index.json 由 Windows 校验端生成，须等待 seal 包和全部先前包验证成功。"]
    save("cost.json",audit)
    save("A16_RECEIPT.md","\n\n".join(text)+"\n")
    sums={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(W.rglob("*"))
          if p.is_file() and p.name!="SHA256SUMS" and not p.name.endswith(".part")}
    p=save("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in sums.items()))
    # Emit only members not already delivered, including all previously unsent logs.
    import tarfile
    sent={}
    for arc in sorted((RUN/"outbox").glob("*.tar.gz")):
        with tarfile.open(arc,"r:gz") as t:
            for m in json.load(t.extractfile("manifest.json"))["members"]:sent[m["path"]]=m["sha256"]
    files=[ROOT/k for k,h in sums.items() if sent.get(k)!=h]
    for f in files:
        if f.name!="A16_RECEIPT.md":packet("final_"+f.stem,[f])
    final=packet("seal",[p,W/"A16_RECEIPT.md"])
    print("SEALED",RID,final["seq"],"threshold",core["threshold_pass"],"engineering",passed)
def restore(rid):
    check(not REMOTE and re.fullmatch(r"a16_00109_\d{8}T\d{6}Z_[a-f0-9]{8,16}",rid),"local A16 only")
    run=ROOT/"runs"/rid
    check(run.resolve()==run,"redirected restore")
    idx=load(run/"verified_index.json")
    last=max(idx)
    check(idx[last]["step"]=="seal" and len(idx)==int(last),"incomplete packets")
    dest=run/"restored"
    for seq,r in sorted(idx.items()):
        check(sha(run/(seq+".tar.gz"))==r["packet_sha256"],"packet "+seq)
        for m in r["members"]:
            rel=m["path"]
            if not rel.startswith("runs/"+rid+"/work/"):continue
            a=run/r["payload_dir"]/rel
            b=dest/rel
            check(a.resolve().is_relative_to(run) and b.resolve().is_relative_to(run) and sha(a)==m["sha256"],"member")
            b.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(a,b)
    work=dest/"runs"/rid/"work"
    n=verify_tree(dest,work/"SHA256SUMS")
    dest_receipt=ROOT/"A16_RECEIPT.md"
    check(not dest_receipt.is_symlink(),"unsafe receipt")
    shutil.copyfile(work/"A16_RECEIPT.md",dest_receipt)
    print("VERIFIED",len(idx),"packets",n,"hashes",work)
if __name__=="__main__":
    if "--selftest" in sys.argv:selftest()
    elif "--restore" in sys.argv:restore(sys.argv[-1])
    elif "--init" in sys.argv:init()
    elif "--seal" in sys.argv:seal()
    else:raise SystemExit("choose --selftest, --init, --seal or --restore RUN_ID")
