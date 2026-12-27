"""GPU training smoke test on the original first-domain data, using official train ROIs."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from external_pilot import UNet

def datasets():
    volumes=[]
    for p in sorted(Path("prepared").glob("*.npz")):
        with np.load(p) as z:
            if z["partition"].item()!="train":
                continue
            x,y,c,s=z["x"],z["labels"],z["cloud"],z["snow"]
            if not np.isin(y,[0,1]).any(): continue
            valid=(c<=100)&(s<20)&(x!=0).any(1)
            clouds=((c>=60)&valid).sum((1,2))/np.maximum(1,valid.sum((1,2)))
            clean=np.flatnonzero(clouds<.05)
            cloudy=np.flatnonzero(clouds>=.1)
            if len(clean) and len(cloudy):
                dates=z["dates"]
                d=np.array([np.datetime64(str(v)[:4]+"-"+str(v)[4:6]+"-"+str(v)[6:8]) for v in dates])
                pairs=[(i,j) for i in clean for j in cloudy if 0<abs((d[i]-d[j]).astype('timedelta64[D]').astype(int))<=30]
                if pairs: volumes.append((x,y,c,s,pairs))
    return volumes

def batch(roi,rng):
    x,y,c,s,pairs=roi
    i,j=pairs[int(rng.integers(len(pairs)))]
    r=int(rng.integers(max(1,y.shape[0]-32+1))); q=int(rng.integers(max(1,y.shape[1]-32+1)))
    a=np.s_[r:r+32,q:q+32]
    y=np.where((c[i][a]<60)&(s[i][a]<20)&(s[j][a]<20)&(c[j][a]<=100)&
               (x[i,:,a[0],a[1]]!=0).any(0)&(x[j,:,a[0],a[1]]!=0).any(0),y[a],-100)
    if not (y>=0).any(): return None
    def image(ix):
        f=np.clip(x[ix,:,a[0],a[1]].astype(np.float32)/10000,0,1)
        return torch.from_numpy((f-.2)/.2).cuda()[None]
    return image(i),image(j),torch.from_numpy(y).long().cuda()[None]

def main():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    rng=np.random.default_rng(13)
    pool=datasets()
    assert pool,"No eligible train ROI pairs"
    group=sys.argv[1]
    model=UNet().cuda().train()
    for phase,lr,num in (("initial",1e-3,40),("gentle",1e-5,20)):
        opt=torch.optim.AdamW(model.parameters(),lr=lr)
        for step in range(num):
            while True:
                pick=batch(pool[int(rng.integers(len(pool)))],rng)
                if pick is not None: break
            x,z,y=pick
            l=model(x)
            loss=F.cross_entropy(l,y)
            if group=="CACstar":
                g=model(z)
                mask=y.ne(-100)
                loss=loss+.2*F.cross_entropy(g,y)+F.kl_div(g.permute(0,2,3,1)[mask].log_softmax(-1),
                          l.detach().permute(0,2,3,1)[mask].softmax(-1),reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==0 or (step+1)%10==0:
                print("GPU_SMOKE_UPDATE",group,phase,step+1,num,float(loss.item()),flush=True)
        torch.save(model.state_dict(),f"smoke_{group}_{phase}.pt")
    print("GPU_SMOKE_COMPLETE",group,"train_rois",len(pool),flush=True)

if __name__=="__main__":main()
