"""One-epoch 2x2 ablation. Only the target-domain training and validation splits are used."""
import json, tarfile, hashlib
from pathlib import Path
import torch
import flair_formal_train as f
import flair_long100 as schedule
import flair_recovery as r
from flair_formal_stage import digest

def run(seed):
    source=f"{r.base}/long100-v1/{r.sha}/CACstar/seed{seed}"
    out=Path("factorial")/f"seed{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"verified").exists():
        return
    checkpoint=r.read_pt(source,"checkpoint.pt","valid_receipt.txt")
    assert checkpoint["identity"][:3]==(r.sha,"CACstar",seed)
    assert checkpoint["identity"][3:]==tuple(digest(p) for p in ("flair_long100.py","flair_formal_train.py","external_pilot.py","cloud_haze_v2.py"))
    receipt=r.get(source+"/valid_receipt.txt").decode()
    hashes={url:h for h,url in (line.split() for line in receipt.splitlines())}
    scores={}
    model=f.UNet().cuda()
    for stage in ("before","after"):
        url=source+f"/valid_{stage}.csv"
        data=r.get(url)
        assert hashlib.sha256(data).hexdigest()==hashes[url]
        path=out/f"archive_{stage}.csv"
        path.write_bytes(data)
        scores["archive_"+stage]=schedule.score(path)
    for stage,ce,kl in [("clean",0,0),("ce",0.2,0),("kl",0,1),("mixed",0.2,1)]:
        model.load_state_dict(checkpoint["before"],strict=True)
        torch.manual_seed(seed)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
        # Preserve the original batch order, paired crops, clipping and update rule.
        code=Path("flair_formal_train.py").read_text()
        assert code.count("loss=loss+.2*ce")==1
        code=code.replace("loss=loss+.2*ce",f"loss=loss+{ce}*ce")
        namespace=dict(vars(f))
        exec(compile(code,"matched_train.py","exec"),namespace)
        group="CACstar" if kl else ("CACNoKL" if ce else "A")
        steps=namespace["train_epoch"](model,opt,schedule.pairs,seed,100,group,real=True)
        assert steps==checkpoint["steps"]==101
        weight=out/f"{stage}.pt"
        schedule.atomic(dict(model=model.state_dict(),seed=seed,steps=steps,ce=ce,kl=kl),weight)
        target=out/f"{stage}.csv"
        f.evaluate(model,r.manifest,"CACstar",seed,stage,"valid",target)
        scores[stage]=schedule.score(target)
        print("RESULT",seed,stage,scores[stage],flush=True)
    (out/"info.json").write_text(json.dumps(dict(seed=seed,source=source,hashes=hashes,manifest=r.sha,lr=1e-5,steps=steps,scores=scores),indent=2))
    archive=out.parent/f"seed{seed}.tar.gz"
    with tarfile.open(archive,"w:gz") as t:
        for p in list(out.glob("*.csv"))+list(out.glob("*.pt"))+[out/"info.json",Path(__file__),Path("flair_formal_train.py"),Path("flair_long100.py"),Path("flair_recovery.py"),Path("flair_formal_stage.py"),Path("external_pilot.py"),Path("cloud_haze_v2.py")]:
            t.add(p,arcname=p.name)
    tag=f"{r.base}/last-epoch-factorial-v1/{r.sha}/seed{seed}"
    rec=out.parent/f"seed{seed}_receipt.txt"
    f.publish([archive],tag,rec)
    assert r.get(tag+"/"+rec.name)==rec.read_bytes()
    (out/"verified").touch()
    print("VERIFIED",seed,flush=True)

if __name__=="__main__":
    for seed in (13,14,15):
        run(seed)
