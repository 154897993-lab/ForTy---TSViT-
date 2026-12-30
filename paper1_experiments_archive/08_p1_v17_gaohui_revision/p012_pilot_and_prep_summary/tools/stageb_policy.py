"""Downstream adapters for frozen A16/B0 evidence. Never rewrite a parent table."""
from pathlib import Path
import json,csv,collections
import numpy as np

def center(a,n=128):
    i=(a.shape[-1]-n)//2
    if a.shape[-2:]!=(n+2*i,n+2*i) or i<0:raise ValueError("bad context")
    return a[...,i:i+n,i:i+n]

def canonical_inputs(raw256,observed256,scl256,other128,other_obs128):
    """RGN = B4/B3/B8 in this exact order. Seven remaining BOA planes in model order.
    Pass the unmodified 128 SCL mask back to the selection audit before inference.
    """
    rgb=np.asarray(raw256,dtype=np.float32)
    obs=np.asarray(observed256,dtype=bool)
    rest=np.asarray(other128,dtype=np.float32)
    if rgb.shape!=(3,256,256) or obs.shape!=(256,256) or scl256.shape!=(256,256) or rest.shape!=(7,128,128) or other_obs128.shape!=rest.shape:
        raise ValueError("shape")
    obs=obs&np.isfinite(rgb).all(0)
    if (rgb[:,obs]<=-1).any():raise ValueError("nodata or unexpected BOA range")
    frame=np.where(obs[None],rgb,np.float32(-1))
    x=np.zeros((10,128,128),np.float32)
    x[[2,1,6]]=center(rgb)
    x[[0,3,4,5,7,8,9]]=rest
    valid=center(obs)&np.asarray(other_obs128,bool).all(0)&np.isfinite(rest).all(0)
    model=np.where(valid[None],np.clip(x,0,1),np.float32(0))
    return frame,model.transpose(1,2,0),valid,center(scl256).copy()

def check_selection(scl,valid,numerator,denominator):
    ds=np.isin(scl,range(2,12))
    num=int(np.isin(scl,[3,8,9,10]).sum())
    if (num,int(ds.sum()))!=(int(numerator),int(denominator)):
        raise ValueError("canonical SCL differs; recompute ordering before scoring")
    if (ds&valid).sum()*100<95*128*128:raise ValueError("intersection")

def batch_guard(single,batch):
    if single.shape!=batch.shape or single.shape[-2:]!=(256,256):raise ValueError("compare full 256 predictions")
    if not np.isin(single,[0,1,2,3]).all():raise ValueError("OCM class")
    n=int(np.count_nonzero(single!=batch))
    return dict(diff=n,batch_allowed=n==0,center=center(single).copy())

def audit():
    parent=Path(__file__).resolve().parents[2]
    b=parent/"p012_stageB_prep"
    run=parent/"p012_pilot_00109/runs/a16_00109_20261229T160850Z_f64e67794951"
    w=run/"restored/runs"/run.name/"work"
    def rows(p):
        with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
    events=list(map(json.loads,(w/"http_events.jsonl").read_bytes().splitlines()))
    lost=[];recovered=[]
    for j,r in enumerate(events):
        if not r.get("final_error"):continue
        key=("step","slot_or_control","band","asset_hash","method","range_req")
        ok=any(all(t.get(k)==r.get(k) for k in key) and t["status"]==206 and
               t["bytes_sent"]==t["content_length"]>0 and not t.get("final_error") for t in events[j+1:])
        (recovered if ok else lost).append(r["slot_or_control"])
    md=rows(b/"test_20148_metadata.csv")
    z=[r["patch_id"] for r in md if int(r["valid_pixels"])==0]
    oc=rows(w/"ocm_6branch.csv")
    by={r["local_model"]:r for r in rows(b/"s0_full_20148_reconciliation.csv")}
    checks={}
    for name,r in by.items():
        checks[name]=dict(exact=r["confusion_equal"]=="True",
            cm_l1_pct=100*int(r["confusion_abs_sum_diff"])/int(r["valid_pixels_local"]),
            largest_cell_pct=100*int(r["confusion_max_abs_diff"])/int(r["valid_pixels_local"]))
    return dict(failed_attempts=len(recovered)+len(lost),recovered=recovered,unresolved=lost,
        zero_valid=z,observed_classes=8,strict_models=checks,
        review_center=[r["slot"] for r in oc if r["branch"]=="raw256" and
                       (float(r["center_max_delta"])>1e-6 or int(r["scl_mismatch"]))],
        raw256_batch_diff=sum(int(r["batch_diff"]) for r in oc if r["branch"]=="raw256"))
if __name__=="__main__":
    a=np.ones((3,256,256),np.float32)*1.1
    a[0,80,80]=-.02
    f,x,v,s=canonical_inputs(a,np.ones((256,256),bool),np.full((256,256),8),
                             np.zeros((7,128,128)),np.ones((7,128,128),bool))
    assert f.max()>1 and f.min()<0 and x.max()==1 and x.min()==0 and x[16,16,2]==0
    check_selection(s,v,16384,16384)
    assert not batch_guard(np.zeros_like(f),np.ones_like(f))["batch_allowed"]
    summary=audit()
    assert len(summary["zero_valid"])==17 and not summary["unresolved"] and summary["raw256_batch_diff"]==0
    print(json.dumps(summary))
