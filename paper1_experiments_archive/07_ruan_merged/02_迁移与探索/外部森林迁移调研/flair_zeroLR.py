import csv, json, hashlib, io, tarfile, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
import flair_formal_train as f
import flair_long100 as schedule
import flair_recovery as r
from flair_formal_stage import digest,put

import functools
f.load=functools.lru_cache(maxsize=1700)(f.load.__wrapped__)
MODES=("5e-6","2e-6","1e-6","5e-7","1e-7")
EPOCHS=1
EVAL={1}
ROOT=Path("zeroLR")
ROOT.mkdir(exist_ok=True)
TAG=f"{r.base}/zeroLR-v1/{r.sha}"
CODE=digest(__file__)

def blend(x,c,s,d,date):
    raw=x[d[date]].astype(np.float32)
    past=[t for t in d if t<date]
    if not past:return raw
    i=d[max(past)]
    mask=(c[i]<60)&(s[i]<20)&(x[i]!=0).any(0)
    raw[:,mask]=(raw[:,mask]+x[i][:,mask])*.5
    return raw
def batch_data(item,rng,mode):
    y,d,x,c,s=f.load("train",item["roi"])
    a,b=d[item["clear"]],d[item["cloud"]]
    valid=f.view(y,x[a],c[a],s[a])[1] & f.view(y,x[b],c[b],s[b])[3]
    coords=np.argwhere(valid)
    if not len(coords):return None
    center=coords[int(rng.integers(len(coords)))]
    row,col=[max(0,min(int(v)-f.SIZE//2,n-f.SIZE)) for v,n in zip(center,y.shape)]
    area=np.s_[row:row+f.SIZE,col:col+f.SIZE]
    h,w=valid[area].shape
    img=np.zeros((2,10,64,64),np.float32)
    img[:,:,:h,:w]=f.norm(x[[a,b],:,area[0],area[1]])
    label=np.full((64,64),-100,np.int64)
    label[:h,:w]=np.where(valid[area],y[area],-100)
    prob=np.zeros((64,64),np.float32)
    prob[:h,:w]=c[b][area]/100
    if mode=="pure90":
        strict=np.load("pure90/"+item["roi"]+".npy")
        label[:h,:w][strict[area]<0]=-100
    if mode=="history":
        img[1,:,:h,:w]=f.norm(blend(x,c,s,d,item["cloud"])[:,area[0],area[1]])
    return img,label,prob

def cohorts(seed):
    pairs=schedule.pairs
    frac={(a["roi"],a["date"]):float(a["cloud_fraction"]) for a in r.manifest["records"] if a["partition"]=="train"}
    rng=np.random.default_rng(seed+777)
    order=rng.permutation(len(pairs))
    result={"zero":[i for i,a in enumerate(pairs) if frac[a["roi"],a["clear"]]==0],"short":[i for i,a in enumerate(pairs) if a["days"]<=10],"control437":order[:437],"control564":order[:564]}
    assert len(result["zero"])==564 and len(result["short"])==437
    return result, np.array([int(frac[a["roi"],a["cloud"]]*5) if frac[a["roi"],a["cloud"]]<1 else 4 for a in pairs])
def batches(seed,epoch,mode,sets):
    rng=np.random.default_rng(seed*17+99+epoch)
    pool,bins=sets
    order=rng.permutation(pool.get(mode,len(schedule.pairs)))
    if mode=="balanced":
        order=rng.permutation(np.concatenate([rng.choice(np.flatnonzero(bins==i),242,replace=True) for i in range(5)]))
    for off in range(0,len(order),12):
        items=[batch_data(schedule.pairs[i],rng,mode) for i in order[off:off+12]]
        images,labels,p=map(np.stack,zip(*items))
        assert (labels!=-100).any()
        yield (torch.from_numpy(v).cuda() for v in (images,labels,p))

def validation(history=False):
    groups=defaultdict(list)
    for row in r.manifest["records"]:
        if row["partition"]!="valid":continue
        y,d,x,c,s=f.load("valid",row["roi"])
        t=d[row["date"]]
        raw,_,cloud,valid=f.view(y,x[t],c[t],s[t])
        if history:raw=blend(x,c,s,d,row["date"])
        groups[y.shape].append((row,f.norm(raw),y,valid,cloud))
    assert sum(map(len,groups.values()))==1000
    chunks=[]
    for rows in groups.values():
        for start in range(0,len(rows),12):
            keys,x,y,valid,cloud=zip(*rows[start:start+12])
            chunks.append((keys,torch.from_numpy(np.stack(x)).cuda(),np.stack(y),np.stack(valid),np.stack(cloud)))
    return chunks

@torch.inference_mode()
def evaluate(net,chunks,path):
    net.eval()
    totals=np.zeros((2,4),np.int64)
    with path.open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["roi","date","scene","region","tn","fp","fn","tp"])
        for keys,x,y,valid,cloud in chunks:
            pred=net(x).argmax(1).cpu().numpy()
            for j,row in enumerate(keys):
                for region,mask in (("full",valid[j]),("cloud",cloud[j])):
                    if region=="cloud" and row["view"]=="clear":continue
                    v=np.bincount(2*y[j][mask]+pred[j][mask],minlength=4)
                    writer.writerow([row["roi"],row["date"],row["view"],region,*v])
                    if row["view"]=="clear":totals[0]+=v
                    elif region=="cloud":totals[1]+=v
    return [round(float(100*tp/(tp+fp+fn)),5) for tn,fp,fn,tp in totals]

def upload(seed,epoch,folder):
    blob=ROOT/f"s{seed}_e{epoch}.tar.gz"
    with tarfile.open(blob,"w:gz",compresslevel=1) as tar:
        for path in [*folder.glob("*.csv"),folder/"state.pt",folder/"log.json",Path(__file__)]:
            tar.add(path,arcname=path.name)
    url=TAG+"/"+blob.name
    put(blob,url)
    assert hashlib.sha256(r.get(url)).hexdigest()==digest(blob)
    receipt=blob.with_suffix(".txt")
    receipt.write_text(f"{digest(blob)}  {url}\n")
    put(receipt,TAG+"/"+receipt.name)
    assert r.get(TAG+"/"+receipt.name)==receipt.read_bytes()
    print("S3_OK",seed,epoch,flush=True)

def train(seed,chunks):
    folder=ROOT/str(seed)
    folder.mkdir(exist_ok=True)
    src=f"{r.base}/long100-v1/{r.sha}/CACstar/seed{seed}"
    ck=r.read_pt(src,"checkpoint.pt","valid_receipt.txt")
    assert ck["identity"][:3]==(r.sha,"CACstar",seed)
    assert ck["identity"][3:]==tuple(digest(n) for n in ("flair_long100.py","flair_formal_train.py","external_pilot.py","cloud_haze_v2.py"))
    ref=f.UNet().cuda().eval().requires_grad_(False)
    ref.load_state_dict(ck["before"])
    nets={mode:f.UNet().cuda() for mode in MODES}
    opts={m:torch.optim.AdamW(net.parameters(),lr=float(m)) for m,net in nets.items()}
    state=folder/"state.pt"
    log=[]
    start=1
    if state.exists():
        last=torch.load(state,map_location="cpu",weights_only=True)
        assert last["code"]==CODE and last["seed"]==seed
        for m in MODES:
            nets[m].load_state_dict(last["nets"][m])
            opts[m].load_state_dict(last["opts"][m])
        log=last["log"]
        start=last["epoch"]+1
        (folder/"log.json").write_text(json.dumps(log))
        if start-1 in EVAL and not (ROOT/f"s{seed}_e{start-1}.tar.txt").exists():upload(seed,start-1,folder)
    else:
        for net in nets.values():net.load_state_dict(ck["before"])
        log.append(dict(epoch=0,scores={"before":evaluate(nets[MODES[0]],chunks,folder/"before.csv")}))
    sets=cohorts(seed)
    for epoch in range(start,EPOCHS+1):
        timer=time.monotonic()
        for net in nets.values():net.train()
        steps={}
        for mode,net in nets.items():
            for step,(images,labels,p) in enumerate(batches(seed,epoch,"zero",sets),1):
                valid=labels!=-100
                logits=net(images[:,0])
                z=net(images[:,1])
                kl=F.kl_div(z.log_softmax(1),logits.detach().softmax(1),reduction="none").sum(1)
                loss=F.cross_entropy(logits,labels)+.2*F.cross_entropy(z,labels)+(kl*(1-p))[valid].mean()
                opt=opts[mode]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            assert step==47
            steps[mode]=step
            print("MODE",seed,epoch,mode,step,flush=True)
        scores={}
        if epoch in EVAL:
            for m,net in nets.items():
                scores[m]=evaluate(net,chunks,folder/f"{m}_{epoch}.csv")
        log.append(dict(epoch=epoch,steps=steps,scores=scores))
        print("EPOCH",seed,epoch,round(time.monotonic()-timer,2),scores,flush=True)
        schedule.atomic(dict(code=CODE,epoch=epoch,log=log,seed=seed,nets={m:n.state_dict() for m,n in nets.items()},opts={m:o.state_dict() for m,o in opts.items()}),state)
        (folder/"log.json").write_text(json.dumps(log))
        if epoch in EVAL:upload(seed,epoch,folder)

if __name__=="__main__":
    torch.set_num_threads(2)
    chunks=validation()

    for seed in (13,14,15):train(seed,chunks)
    print("ALL_DONE",flush=True)


