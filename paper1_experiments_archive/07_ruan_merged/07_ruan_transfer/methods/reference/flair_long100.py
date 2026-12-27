"""FLAIR long schedule. Only training and validation are accessible in this entry point."""
import math,time,sys,json,hashlib,csv,functools
from pathlib import Path
import torch
import flair_formal_train as f
from flair_formal_stage import digest
f.load=functools.lru_cache(maxsize=2300)(f.load.__wrapped__)
sha=digest(f.MANIFEST)
assert sha=="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
data=json.loads(f.MANIFEST.read_text())
initial=[dict(roi=r["roi"],clear=r["date"],cloud=r["date"]) for r in data["records"] if r["partition"]=="train" and r["view"]=="clear"]
pairs=[r for r in data["pairs"] if r["partition"]=="train"]
assert (len(initial),len(pairs))==(3750,1210)
torch.set_num_threads(2)
def atomic(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)
def score(path):
    totals=[]
    rows=list(csv.DictReader(path.open()))
    for scene,region in [("clear","full"),("cloud","cloud_pixels")]:
        sub=[r for r in rows if r["scene"]==scene and r["region"]==region]
        assert len(sub)==500
        tp,fp,fn=[sum(int(r[k]) for r in sub) for k in ("tp","fp","fn")]
        totals.append(tp/(tp+fp+fn))
    return totals
def run(group,seed):
    assert group in ("A","DualSup","CACstar") and seed in (13,14,15)
    torch.manual_seed(seed)
    root=Path("long100_v1")/group/f"seed{seed}"
    root.mkdir(parents=True,exist_ok=True)
    tag=f"{f.ROOT.rsplit('/',1)[0]}/long100-v1/{sha}/{group}/seed{seed}"
    latest=root/"resume.pt"
    weight=root/"checkpoint.pt"
    curve=root/"curve.json"
    identity=(sha,group,seed,digest(__file__),digest("flair_formal_train.py"),digest("external_pilot.py"),digest("cloud_haze_v2.py"))
    model=f.UNet().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    history=[]; best=-1.; before=None; chosen=0; start=0
    if latest.exists():
        state=torch.load(latest,map_location="cpu",weights_only=True)
        assert state["identity"]==identity
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start,best,before,chosen,history=[state[k] for k in ("epoch","best","before","chosen","history")]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    print("START",group,seed,start,flush=True)
    for e in range(start+1,101):
        t=time.monotonic()
        lr=1e-5+(.001-1e-5)*(1+math.cos(math.pi*(e-1)/99))/2
        opt.param_groups[0]["lr"]=lr
        steps=f.train_epoch(model,opt,initial,seed,e-1,group)
        row=dict(epoch=e,lr=lr,steps=steps,train_seconds=time.monotonic()-t)
        if e%5==0:
            result=root/"valid_current.csv"
            f.evaluate(model,data,group,seed,str(e),"valid",result)
            clear,cloud=score(result)
            metric=(clear+cloud)/2
            row.update(clear=clear,cloud=cloud,metric=metric)
            if metric>best:
                best,chosen=metric,e
                before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row["seconds"]=time.monotonic()-t
        history.append(row)
        atomic(dict(identity=identity,epoch=e,model=model.state_dict(),opt=opt.state_dict(),best=best,before=before,chosen=chosen,history=history,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),latest)
        print("EPOCH",group,seed,row,flush=True)
        if e==1 or e%10==0:
            f.publish([latest],tag+f"/epoch{e:03}",root/f"backup{e:03}.txt")
            print("BACKUP_OK",e,flush=True)
    curve.write_text(json.dumps(history,indent=2))
    model.load_state_dict(before)
    steps=f.train_epoch(model,torch.optim.AdamW(model.parameters(),lr=1e-5),pairs,seed,100,group,real=True)
    atomic(dict(before=before,after=model.state_dict(),manifest_sha256=sha,identity=identity,chosen=chosen,steps=steps),weight)
    files=[weight,curve,Path(__file__)]
    for stage in ("after","before"):
        if stage=="before": model.load_state_dict(before)
        path=root/f"valid_{stage}.csv"
        f.evaluate(model,data,group,seed,stage,"valid",path)
        print(stage,score(path))
        files.append(path)
    f.publish(files,tag,root/"valid_receipt.txt")
    print("DONE_VERIFIED",group,seed,chosen,flush=True)
if __name__=="__main__": run(sys.argv[1],int(sys.argv[2]))
