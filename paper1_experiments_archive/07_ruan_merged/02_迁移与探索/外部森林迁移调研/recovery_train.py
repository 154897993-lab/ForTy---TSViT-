"""Train and evaluate frozen FLAIR-HUB cohorts with a common experimental protocol."""
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from cloud_haze_v2 import apply_training_cloud
from external_pilot import UNet
from flair_formal_stage import ROOT,aws,put

MANIFEST=Path("formal_manifest.json")
STD=.2
CENTER=.2
SIZE=64

@lru_cache(maxsize=16)
def load(split,roi):
    location="test" if split=="test" else "development"
    with np.load(Path("formal_data")/location/f"{roi}.npz") as f:
        return (f["labels"],{d:i for i,d in enumerate(f["dates"].astype(str))},f["x"],f["cloud"],f["snow"])

def view(y,x,c,s):
    valid=(y>=0)&(c<=100)&(s<20)&(x!=0).any(0)
    return x,valid&(c<60),valid&(c>=60),valid

def norm(raw):
    return (np.clip(raw.astype(np.float32)/10000,0,1)-CENTER)/STD

def crop(roi,clear,date,rng):
    y,d,x,c,s=load("train",roi)
    a,b=d[clear],d[date]
    _,clean,_,_=view(y,x[a],c[a],s[a])
    _,_,_,valid=view(y,x[b],c[b],s[b])
    valid = clean & valid
    coords=np.argwhere(valid)
    if not len(coords): return None
    r0,c0=coords[int(rng.integers(len(coords)))]
    r=max(0,min(int(r0)-SIZE//2,y.shape[0]-SIZE))
    q=max(0,min(int(c0)-SIZE//2,y.shape[1]-SIZE))
    area=np.s_[r:r+SIZE,q:q+SIZE]
    y_out=np.full((SIZE,SIZE),-100,dtype=np.int64)
    h,w=y[area].shape
    y_out[:h,:w]=np.where(valid[area],y[area],-100)
    pair=[]
    for index in (a,b):
        buffer=np.full((10,SIZE,SIZE),CENTER,dtype=np.float32)
        buffer[:,:h,:w]=np.clip(x[index,:,area[0],area[1]].astype(np.float32)/10000,0,1)
        pair.append(buffer)
    return (*pair,y_out)

def train_epoch(model,optimizer,records,seed,epoch,group,real=False):
    model.train()
    rng=np.random.default_rng(seed*17+epoch)
    order=rng.permutation(len(records))
    total=0
    for off in range(0,len(order),12):
        xs,cs,ys=[],[],[]
        for k in order[off:off+12]:
            item=records[k]
            patch=crop(item["roi"],item["clear"],item["cloud"],rng)
            if patch is None: continue
            x,y,label=patch
            if not real and group!="A":
                stack=np.repeat(x.transpose(1,2,0)[None],4,axis=0)
                synthetic=apply_training_cloud(stack,int(k),seed,epoch,max_seasons=1)
                y=synthetic.x_cloud[synthetic.affected_seasons[0]].transpose(2,0,1)
            xs.append(x);cs.append(y);ys.append(label)
        if not xs: continue
        a=torch.from_numpy((np.stack(xs)-CENTER)/STD).cuda()
        b=torch.from_numpy((np.stack(cs)-CENTER)/STD).cuda()
        labels=torch.from_numpy(np.stack(ys)).cuda()
        if group=="ACloudAug":
            n=len(a)
            flags=np.array([False]*n+[True]*n)
            rng.shuffle(flags)
            mask=torch.from_numpy(flags).cuda()[:,None,None,None]
            augmented=torch.where(mask,b.repeat(2,1,1,1),a.repeat(2,1,1,1))
            loss=F.cross_entropy(model(augmented),labels.repeat(2,1,1))
        else:
            logits=model(a)
            loss=F.cross_entropy(logits,labels)
        if group not in ("A","ACloudAug"):
            degraded=model(b)
            ce=F.cross_entropy(degraded,labels)
            if group=="DualSup":
                loss=(loss+.5*ce)/1.5
            else:
                loss=loss+.1*ce
                if group=="CACstar":
                    valid=labels.ne(-100)
                    loss=loss+F.kl_div(degraded.permute(0,2,3,1)[valid].log_softmax(-1),
                                      logits.detach().permute(0,2,3,1)[valid].softmax(-1),reduction="batchmean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        total+=1
        if total==1 or total%50==0:
            print("FORMAL_UPDATE",group,seed,epoch,total,len(order),float(loss.item()),flush=True)
    assert total>0
    return total

def evaluate(model,manifest,group,seed,stage,target,path):
    model.eval()
    pairs={(p["roi"],p["cloud"]):p["clear"] for p in manifest["pairs"] if p["partition"]==target}
    with path.open("w",newline="") as file, torch.inference_mode():
        w=csv.writer(file)
        w.writerow(["method","seed","stage","split","roi","date","scene","cover","region","tn","fp","fn","tp"])
        for r in sorted((r for r in manifest["records"] if r["partition"]==target),key=lambda v:(v["roi"],v["date"])):
            y,dates,x,c,s=load(target,r["roi"])
            ix=dates[r["date"]]
            scene,clear,cloud,valid=view(y,x[ix],c[ix],s[ix])
            def infer(raw):
                return model(torch.from_numpy(norm(raw)[None]).cuda())[0].argmax(0).cpu().numpy()
            p=infer(scene)
            metrics={"full":(valid,p),"clear_pixels":(clear,p),"cloud_pixels":(cloud,p)}
            ref=pairs.get((r["roi"],r["date"]))
            if ref:
                ri=dates[ref]
                _,ref_clear,_,_=view(y,x[ri],c[ri],s[ri])
                matched=cloud&ref_clear
                metrics.update(paired_cloud=(matched,p),paired_clear=(matched,infer(x[ri])))
            for region,(mask,pred) in metrics.items():
                counts=np.bincount(2*y[mask]+pred[mask],minlength=4)
                w.writerow([group,seed,stage,target,r["roi"],r["date"],r["view"],r["cloud_fraction"],*([region]+counts.tolist())])
    print("FORMAL_SCORED",group,seed,stage,target,flush=True)

def publish(paths,tag,receipt):
    lines=[]
    for path in paths:
        data=path.read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        url=f"{tag}/{path.name}"
        put(path,url)
        assert hashlib.sha256(aws("s3","cp",url,"-","--only-show-errors")).hexdigest()==sha
        lines.append(f"{sha}  {url}")
    receipt.write_text("\n".join(lines)+"\n")
    put(receipt,f"{tag}/{receipt.name}")

def main():
    torch.set_num_threads(2)
    mode,group,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
    torch.manual_seed(seed)
    manifest=json.loads(MANIFEST.read_text())
    sha=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    run=Path("formal_runs")/group/f"seed{seed}"
    run.mkdir(parents=True,exist_ok=True)
    model=UNet().cuda()
    tag=f"{ROOT}/{sha}/{group}/seed{seed}"
    weight=run/"checkpoint.pt"
    if mode=="train":
        initial=[{"roi":row["roi"],"clear":row["date"],"cloud":row["date"]} for row in manifest["records"] if row["partition"]=="train" and row["view"]=="clear"]
        gentle=[row for row in manifest["pairs"] if row["partition"]=="train"]
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        for epoch in (0,1):
            train_epoch(model,optimizer,initial,seed,epoch,group)
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        train_epoch(model,torch.optim.AdamW(model.parameters(),lr=1e-5),gentle,seed,2,group,real=True)
        torch.save({"before":before,"after":model.state_dict(),"manifest_sha256":sha},weight)
        publish([weight],tag,run/"weights_receipt.txt")
    checkpoint=torch.load(weight,map_location="cpu",weights_only=True)
    assert checkpoint["manifest_sha256"]==sha
    target="test" if mode=="test" else "valid"
    files=[]
    for stage in ("before","after"):
        model.load_state_dict(checkpoint[stage],strict=True)
        path=run/f"{target}_{stage}.csv"
        evaluate(model,manifest,group,seed,stage,target,path)
        files.append(path)
    publish(files,tag,run/f"{target}_receipt.txt")
    print("FORMAL_S3_VERIFIED",group,seed,target,flush=True)

if __name__=="__main__":
    main()
