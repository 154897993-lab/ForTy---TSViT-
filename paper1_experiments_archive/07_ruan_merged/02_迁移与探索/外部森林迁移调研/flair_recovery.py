import json,tarfile,sys,io,hashlib,functools,csv
from pathlib import Path
import numpy as np
import torch
import flair_formal_train as f
from flair_formal_stage import ROOT,aws,digest,fetch
from flair_long100 import score,atomic
sha=digest('formal_manifest.json')
assert sha=="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
base=ROOT.rsplit('/',1)[0]
manifest=json.loads(Path('formal_manifest.json').read_text())
torch.set_num_threads(2)
def get(url):
    return aws("s3","cp",url,"-","--only-show-errors")
def restore():
    dest=Path("formal_data/development")
    dest.mkdir(parents=True,exist_ok=True)
    for side in (1,2):
        tag=f"{ROOT}/{sha}/development/development-gpu{side}"
        meta=json.loads(get(tag+".json"))
        assert meta["manifest_sha256"]==sha
        tar=Path(f"dev{side}.tar")
        if not tar.exists() or digest(tar)!=meta["sha256"]:
            fetch(tag+".tar",tar)
        assert digest(tar)==meta["sha256"]
        with tarfile.open(tar) as archive:
            for item in archive:
                assert item.isfile() and item.name==Path(item.name).name and item.name.endswith(".npz")
                (dest/item.name).write_bytes(archive.extractfile(item).read())
    assert all((dest/(r["roi"]+".npz")).exists() for r in manifest["records"] if r["partition"]!="test")
    print("RESTORED",flush=True)
def read_pt(tag,name,receipt):
    expected={url:h for h,url in (line.split() for line in get(tag+"/"+receipt).decode().splitlines())}
    url=tag+"/"+name
    b=get(url)
    assert hashlib.sha256(b).hexdigest()==expected[url]
    return torch.load(io.BytesIO(b),map_location="cpu",weights_only=True)
def experiment(group,seed):
    key=f"{group}/seed{seed}"
    src=f"{base}/long100-v1/{sha}/{key}"
    tag=f"{base}/clear-recovery-v1/{sha}/{key}"
    out=Path("recovery")/key
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete").exists():return
    ck=read_pt(src,"checkpoint.pt","valid_receipt.txt")
    assert ck["identity"][:3]==(sha,group,seed)
    curve=json.loads(get(src+"/curve.json"))
    candidates=[row for row in curve if row["epoch"]%10==0 or row["epoch"]==ck["chosen"]]
    choice=max(candidates,key=lambda r:r["clear"])
    epoch=choice["epoch"]
    model=f.UNet().cuda()
    summary=[]
    files=[]
    def measure(name):
        p=out/(name+".csv")
        f.evaluate(model,manifest,group,seed,name,"valid",p)
        clear,cloud=score(p)
        summary.append([name,clear,cloud])
        print("RESULT",key,name,clear,cloud,flush=True)
        files.append(p)
        return clear,cloud
    model.load_state_dict(ck["before"])
    measure("original")
    if epoch!=ck["chosen"]:
        saved=read_pt(src+f"/epoch{epoch:03}","resume.pt",f"backup{epoch:03}.txt")
        assert saved["epoch"]==epoch and saved["identity"][:3]==(sha,group,seed)
        model.load_state_dict(saved["model"])
    a,b=measure(f"clear_priority_{epoch}")
    assert abs(a-choice["clear"])<.0001 and abs(b-choice["cloud"])<.0001
    pairs=[r for r in manifest["pairs"] if r["partition"]=="train"]
    if group!="A":
        for label,lr,method in [("clean",1e-5,"A"),("cleanlow",3e-6,"A"),("halfcloud",1e-5,group)]:
            model.load_state_dict(ck["before"])
            torch.manual_seed(seed)
            opt=torch.optim.AdamW(model.parameters(),lr=lr)
            for e in range(1,4):
                f.train_epoch(model,opt,pairs,seed,99+e,method,real=True)
                if e in (1,3):
                    name=label+str(e)
                    measure(name)
                    weight=out/(name+".pt")
                    atomic(dict(model=model.state_dict(),seed=seed,group=group,epoch=e,lr=lr,manifest=sha),weight)
                    files.append(weight)
    model.load_state_dict(ck["before"])
    multi=out/"three_dates.csv"
    dates={}
    for r in manifest["records"]:
        if r["partition"]=="valid":
            dates.setdefault(r["roi"],[]).append(r["date"])
    model.eval()
    with multi.open("w",newline="") as file,torch.inference_mode():
        w=csv.writer(file)
        w.writerow(["roi","date","scene","region","input","tn","fp","fn","tp"])
        for roi,ds in dates.items():
            if len(ds)<3:continue
            y,idx,x,c,s=f.load("valid",roi)
            for date in ds:
                from datetime import datetime
                parse=lambda d:datetime.strptime(d,"%Y%m%d")
                ids=[idx[d] for d in sorted(ds,key=lambda d:(abs((parse(d)-parse(date)).days),d))[:3]]
                k=ids[0]
                _,clear,cloud,valid=f.view(y,x[k],c[k],s[k])
                common=valid.copy()
                for j in ids[1:]:
                    common &= (x[j]!=0).any(0)&(s[j]<20)&(c[j]<=100)
                scene="clear" if cloud.sum()/valid.sum()<.05 else "cloud"
                for kind,raw in [("single",x[k]),("median",np.median(x[ids],axis=0))]:
                    pred=model(torch.from_numpy(f.norm(raw)[None]).cuda())[0].argmax(0).cpu().numpy()
                    for region,mask in [("full",common),("cloud",common&cloud)]:
                        w.writerow([roi,date,scene,region,kind,*np.bincount(2*y[mask]+pred[mask],minlength=4)])
    info=out/"summary.json"
    info.write_text(json.dumps(summary))
    f.publish(files+[multi,info,Path(__file__),Path("recovery_train.py")],tag,out/"receipt.txt")
    assert get(tag+"/receipt.txt")==(out/"receipt.txt").read_bytes()
    (out/"complete").touch()
    print("VERIFIED",key,flush=True)
if __name__=="__main__":
    import recovery_train as reduced
    f.train_epoch=reduced.train_epoch
    restore()
    for item in sys.argv[1:]:
        g,s=item.split(":")
        experiment(g,int(s))
