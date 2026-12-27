"""Split the final-epoch KL term into complementary pixel regions."""
import csv, json, tarfile, inspect
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
import flair_formal_train as f
import flair_long100 as schedule
import flair_recovery as r
from flair_formal_stage import digest

def crop_with_mask(item,rng):
    y,d,x,c,s=f.load("train",item["roi"])
    a,b=d[item["clear"]],d[item["cloud"]]
    clear=f.view(y,x[a],c[a],s[a])[1]
    _,_,cloud,valid=f.view(y,x[b],c[b],s[b])
    coords=np.argwhere(clear & valid)
    if not len(coords):return None
    twin=np.random.default_rng()
    twin.bit_generator.state=rng.bit_generator.state
    first,second,label=f.crop(item["roi"],item["clear"],item["cloud"],rng)
    center=coords[int(twin.integers(len(coords)))]
    row,col=[max(0,min(int(v)-f.SIZE//2,n-f.SIZE)) for v,n in zip(center,y.shape)]
    area=np.s_[row:row+f.SIZE,col:col+f.SIZE]
    mask=np.zeros_like(label,dtype=bool)
    h,w=cloud[area].shape
    mask[:h,:w]=cloud[area]
    assert np.array_equal(label[:h,:w],np.where((clear&valid)[area],y[area],-100))
    return first,second,label,mask

def batches(seed):
    rng=np.random.default_rng(seed*17+100)
    order=rng.permutation(len(schedule.pairs))
    for off in range(0,len(order),12):
        data=[crop_with_mask(schedule.pairs[i],rng) for i in order[off:off+12]]
        valid=[a for a in data if a is not None]
        if valid:
            a,b,y,mask=map(np.stack,zip(*valid))
            yield tuple(torch.from_numpy(t).cuda() for t in ((a-f.CENTER)/f.STD,(b-f.CENTER)/f.STD,y,mask))

def losses(model,batch):
    a,b,y,mask=batch
    logits=model(a)
    clean=F.cross_entropy(logits,y)
    valid=y.ne(-100)
    observation=model(b).permute(0,2,3,1)[valid]
    teacher=logits.detach().permute(0,2,3,1)[valid]
    kl=F.kl_div(observation.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(-1)
    area=mask[valid]
    return clean,kl[area].sum()/kl.numel(),kl[~area].sum()/kl.numel(),area

def run(seed):
    out=Path("region-kl")/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    if (out/"verified").exists():return
    src=f"{r.base}/long100-v1/{r.sha}/CACstar/seed{seed}"
    ck=r.read_pt(src,"checkpoint.pt","valid_receipt.txt")
    assert ck["identity"][:3]==(r.sha,"CACstar",seed)
    assert ck["identity"][3:]==tuple(digest(p) for p in ("flair_long100.py","flair_formal_train.py","external_pilot.py","cloud_haze_v2.py"))
    model=f.UNet().cuda()
    model.load_state_dict(ck["before"])
    model.train()
    assert not list(model.buffers())
    data=list(batches(seed))
    assert len(data)==ck["steps"]==101
    with (out/"gradient.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(["batch","cloud_pixels","valid_pixels","cloud_kl","noncloud_kl","cloud_cos","noncloud_cos","cloud_grad_norm","noncloud_grad_norm"])
        for i,batch in enumerate(data):
            clean,cloud,other,area=losses(model,batch)
            def gradient(loss):
                return torch.cat([g.flatten() for g in torch.autograd.grad(loss,model.parameters(),retain_graph=True)])
            u,v,t=map(gradient,(clean,cloud,other))
            w.writerow([i,int(area.sum()),area.numel(),cloud.item(),other.item(),F.cosine_similarity(u,v,dim=0).item(),F.cosine_similarity(u,t,dim=0).item(),v.norm().item(),t.norm().item()])
    results={}
    for mode in ("noncloud","cloud"):
        torch.manual_seed(seed)
        model.load_state_dict(ck["before"])
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
        for batch in data:
            clean,cloud,other,_=losses(model,batch)
            loss=clean+(cloud if mode=="cloud" else other)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        schedule.atomic(dict(model=model.state_dict(),seed=seed,mode=mode,manifest=r.sha),out/(mode+".pt"))
        path=out/(mode+".csv")
        f.evaluate(model,r.manifest,"CACstar",seed,mode,"valid",path)
        results[mode]=schedule.score(path)
        print("RESULT",seed,mode,results[mode],flush=True)
    (out/"summary.json").write_text(json.dumps(dict(source=src,seed=seed,scores=results,steps=len(data),lr=1e-5,denominator="all valid pixels")))
    archive=out.parent/f"seed{seed}.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for path in [*out.glob("*"),Path(__file__)]:tar.add(path,arcname=path.name)
    tag=f"{r.base}/last-epoch-region-kl-v1/{r.sha}/seed{seed}"
    rec=out.parent/f"seed{seed}_receipt.txt"
    f.publish([archive],tag,rec)
    assert rec.read_bytes()==r.get(tag+"/"+rec.name)
    (out/"verified").touch()
    print("VERIFIED",seed,flush=True)

if __name__=="__main__":
    for seed in (13,14,15):run(seed)
