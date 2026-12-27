import csv,io,zipfile,hashlib,json,tarfile,statistics,subprocess,os
from pathlib import Path
from collections import defaultdict
import numpy as np

folder=Path("epoch100-diagnosis")
folder.mkdir(exist_ok=True)
groups=("A","CACNoKL","CACstar")
seeds=(13,14,15)
curvefile=next(Path(".").glob("FLAIR-HUB_5组*.zip"))
assert hashlib.sha256(curvefile.read_bytes()).hexdigest() in curvefile.with_suffix(".sha256.txt").read_text()
z=zipfile.ZipFile(curvefile)
curves={}
with (folder/"curves.csv").open("w",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["method","seed","epoch","clear_pct","cloud_pct","selected","best_clear"])
    for g in groups:
        for seed in seeds:
            root=f"{g}/seed{seed}/"
            raw=z.read(root+"curve.json")
            assert hashlib.sha256(raw).hexdigest() in z.read(root+"valid_receipt.txt").decode()
            a=[r for r in json.loads(raw) if "clear" in r]
            assert [r["epoch"] for r in a]==list(range(5,101,5))
            curves[g,seed]=a
            for r in a:
                writer.writerow([g,seed,r["epoch"],100*r["clear"],100*r["cloud"],r==max(a,key=lambda x:x["metric"]),r==max(a,key=lambda x:x["clear"])])
with (folder/"selection.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["rule","group","clear_pct","cloud_pct","epochs_13_14_15"])
    for name,op in [("balanced",lambda a:[max(a,key=lambda x:x["metric"])]),("best_clear",lambda a:[max(a,key=lambda x:x["clear"])]),("last",lambda a:a[-1:]),("last5",lambda a:a[-5:])]:
        for g in groups:
            rows=[r for s in seeds for r in op(curves[g,s])]
            vals=[100*statistics.mean(r[k] for r in rows) for k in ("clear","cloud")]
            print(name,g,*np.round(vals,3))
            w.writerow([name,g,*vals," ".join(str(r["epoch"]) for r in rows)])
k=Path(os.environ["USERPROFILE"])/".ssh"
ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-o",f"UserKnownHostsFile={k/'paper1-spot-00f6c4b5-known_hosts'}","-i",str(k/"paper1-v72-east-forest-key.pem"),"ubuntu@54.242.117.128"]
def metrics(m):
    tn,fp,fn,tp=np.moveaxis(m,-1,0)
    fg=tp/(tp+fp+fn)
    return 100*np.stack([fg,.5*(fg+tn/(tn+fp+fn)),tp/(tp+fp),tp/(tp+fn)],axis=-1)
data={}
for s in seeds:
    path=folder/f"seed{s}.tar.gz"
    receipt=folder/f"seed{s}_receipt.txt"
    if not path.exists():
        shell=f"cd ~/flair-direct-seed13/epoch100-diagnosis && test -e {s}/verified && cat seed{s}_receipt.txt seed{s}.tar.gz"
        res=subprocess.run(ssh+[shell],capture_output=True,timeout=40)
        if res.returncode: print("PENDING",s,res.stderr);exit(1)
        line,blob=res.stdout.split(b"\n",1)
        assert hashlib.sha256(blob).hexdigest()==line.decode().split()[0]
        path.write_bytes(blob)
        receipt.write_bytes(line+b"\n")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt.read_text().split()[0]
    with tarfile.open(path) as t:
        for g in groups:
            data[g,s]=list(csv.DictReader(io.StringIO(t.extractfile(g+".csv").read().decode())))
with (folder/"epoch100.csv").open("w",newline="") as file,(folder/"differences.csv").open("w",newline="") as effects:
    writer=csv.writer(file)
    writer.writerow(["scene","group","seed","forest_iou_pct","miou_pct","precision_pct","recall_pct"])
    w=csv.writer(effects)
    w.writerow(["scene","comparison","seed13","seed14","seed15","mean_pp","roi_low","roi_high"])
    for scene,region in [("clear","full"),("cloud","cloud_pixels")]:
        ref=None
        by=defaultdict(lambda:np.zeros((3,3,4)))
        for i,g in enumerate(groups):
            for j,s in enumerate(seeds):
                keys={}
                for r in data[g,s]:
                    if r["scene"]!=scene or r["region"]!=region:continue
                    v=[int(r[k]) for k in ("tn","fp","fn","tp")]
                    keys[r["roi"],r["date"]]=(sum(v[:2]),sum(v[2:]))
                    by[r["roi"]][i,j]+=v
                if ref is None:ref=keys
                assert len(keys)==500 and keys==ref
        x=np.stack(list(by.values()))
        m=metrics(x.sum(0))
        weights=np.random.default_rng(13).multinomial(len(x),[1/len(x)]*len(x),size=3000)
        boot=metrics((weights@x.reshape(len(x),-1)).reshape(-1,3,3,4))[...,0].mean(2)
        for i,g in enumerate(groups):
            for s,row in zip(seeds,m[i]):writer.writerow([scene,g,s,*row])
            print(scene,g,m[i].mean(0).round(3))
            writer.writerow([scene,g,"mean",*m[i].mean(0)])
        for i,j in [(1,0),(2,1),(2,0)]:
            diff=m[i,:,0]-m[j,:,0]
            ci=np.percentile(boot[:,i]-boot[:,j],[2.5,97.5])
            print(scene,groups[i],groups[j],diff.round(3),diff.mean(),ci.round(3))
            w.writerow([scene,groups[i]+" minus "+groups[j],*diff,diff.mean(),*ci])
