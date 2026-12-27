import csv,io,hashlib,os,subprocess,tarfile,zipfile
from pathlib import Path
import numpy as np
from collections import defaultdict

out=Path("region-kl")
out.mkdir(exist_ok=True)
key=Path(os.environ["USERPROFILE"])/".ssh"
ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o",f"UserKnownHostsFile={key/'paper1-spot-00f6c4b5-known_hosts'}","-i",str(key/"paper1-v72-east-forest-key.pem"),"ubuntu@54.242.117.128"]
def read(archive,name):
    return list(csv.DictReader(io.StringIO(archive.extractfile(name+".csv").read().decode())))
models=["clean","cloud","noncloud","kl"]
values={}
grad=[]
for seed in (13,14,15):
    path=out/f"seed{seed}.tar.gz"
    receipt=out/f"seed{seed}_receipt.txt"
    if not path.exists():
        cmd=f"cd ~/flair-direct-seed13/region-kl && test -e {seed}/verified && cat seed{seed}_receipt.txt seed{seed}.tar.gz"
        proc=subprocess.run(ssh+[cmd],capture_output=True,timeout=45)
        if proc.returncode:print("PENDING",seed,proc.stderr);exit(1)
        line,blob=proc.stdout.split(b"\n",1)
        assert hashlib.sha256(blob).hexdigest()==line.decode().split()[0]
        receipt.write_bytes(line+b"\n")
        path.write_bytes(blob)
    for directory,modes in [(out,("cloud","noncloud")),(Path("factorial"),("clean","kl"))]:
        path=directory/f"seed{seed}.tar.gz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==(directory/f"seed{seed}_receipt.txt").read_text().split()[0]
        with tarfile.open(path) as t:
            for mode in modes:values[mode,seed]=read(t,mode)
            if directory==out:
                rows=read(t,"gradient")
                assert len(rows)==101
                col=lambda k:np.array([float(r[k]) for r in rows])
                a,b=col("cloud_kl"),col("noncloud_kl")
                grad.append([seed,col("cloud_pixels").sum()/col("valid_pixels").sum(),a.sum()/(a+b).sum(),*[v for name in ["cloud","noncloud"] for v in (col(name+"_cos").mean(),(col(name+"_cos")<0).mean(),col(name+"_grad_norm").mean())]])
                print(seed,np.round(grad[-1],4))
with (out/"gradient_summary.csv").open("w",newline="") as file:
    w=csv.writer(file)
    w.writerow(["seed","cloud_fraction","cloud_kl_fraction","cloud_cos_mean","cloud_negative_rate","cloud_grad_norm","noncloud_cos_mean","noncloud_negative_rate","noncloud_grad_norm"])
    w.writerows(grad)
def metric(x):
    tn,fp,fn,tp=np.moveaxis(x,-1,0)
    fg=tp/(tp+fp+fn)
    return 100*np.stack([fg,.5*(fg+tn/(tn+fn+fp)),tp/(tp+fp),tp/(tp+fn)],axis=-1)
with (out/"metrics.csv").open("w",newline="") as file,(out/"effects.csv").open("w",newline="") as ef:
    w=csv.writer(file)
    w.writerow(["scene","mode","seed","forest_iou","miou","precision","recall"])
    ew=csv.writer(ef)
    ew.writerow(["scene","change","seed13","seed14","seed15","mean","low","high"])
    for scene,region in [("clear","full"),("cloud","cloud_pixels")]:
        ref=None
        by=defaultdict(lambda:np.zeros((4,3,4)))
        for i,mode in enumerate(models):
            for j,seed in enumerate((13,14,15)):
                keys={}
                for r in values[mode,seed]:
                    assert r["split"]=="valid"
                    if (r["scene"],r["region"])!=(scene,region):continue
                    v=[int(r[k]) for k in ("tn","fp","fn","tp")]
                    keys[r["roi"],r["date"]]=(sum(v[:2]),sum(v[2:]))
                    by[r["roi"]][i,j]+=v
                if ref is None:ref=keys
                assert len(keys)==500 and keys==ref
        x=np.stack(list(by.values()))
        m=metric(x.sum(0))
        weights=np.random.default_rng(13).multinomial(len(x),[1/len(x)]*len(x),size=3000)
        boot=metric((weights@x.reshape(len(x),-1)).reshape(-1,4,3,4))[...,0].mean(2)
        for i,name in enumerate(models):
            for seed,row in zip((13,14,15),m[i]):w.writerow([scene,name,seed,*row])
            print(scene,name,m[i].mean(0).round(3))
            w.writerow([scene,name,"mean",*m[i].mean(0)])
        for i,j in [(1,0),(2,0),(3,0),(1,2),(3,1),(3,2)]:
            d=m[i,:,0]-m[j,:,0]
            ci=np.percentile(boot[:,i]-boot[:,j],[2.5,97.5])
            print(scene,models[i],models[j],d.round(3),round(d.mean(),3),ci.round(3))
            ew.writerow([scene,models[i]+" minus "+models[j],*d,d.mean(),*ci])
