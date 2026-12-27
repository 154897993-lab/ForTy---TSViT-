"""Collect verified checkpoints and recompute scores on paired validation regions."""
import csv,hashlib,io,json,os,subprocess,tarfile,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np

BASE=Path("adaptive10")
BASE.mkdir(exist_ok=True)
SEEDS=(13,14,15)
STAGES=(1,3,5,7,10)
MODES=("clean","all","equal_cloud","equal_clear","probability","confidence")
KEY=Path(os.environ["USERPROFILE"])/".ssh"
SSH=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=10","-o",f"UserKnownHostsFile={KEY/'paper1-spot-00f6c4b5-known_hosts'}","-i",str(KEY/"paper1-v72-east-forest-key.pem"),"ubuntu@54.242.117.128"]

def fetch(seed):
    path=BASE/f"s{seed}_e10.tar.gz"
    rec=path.with_suffix(".txt")
    if not path.exists():
        cmd=f"""cd ~/flair-direct-seed13/adaptive10 && test -s {rec.name} && cat {rec.name} && aws s3 presign $(awk '{{print $2}}' {rec.name}) --region us-east-1 --expires-in 600"""
        response=subprocess.run(SSH+[cmd],capture_output=True,timeout=60)
        if response.returncode:
            print("PENDING",seed,response.stderr)
            return None
        line,url=response.stdout.splitlines()
        import urllib.request
        assert url.startswith(b"https://paper1-forty-20261125-7a4c.s3")
        try:
            with urllib.request.urlopen(url.decode(),timeout=50) as stream:
                data=stream.read()
        except Exception as err:
            print(type(err).__name__,getattr(err,"code",None))
            return None
        assert hashlib.sha256(data).hexdigest()==line.decode().split()[0]
        rec.write_bytes(line+b"\n")
        path.write_bytes(data)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rec.read_text().split()[0]
    return path

def metrics(x):
    tn,fp,fn,tp=np.moveaxis(x,-1,0)
    iou=tp/(tp+fn+fp)
    return np.stack([iou,(iou+tn/(tn+fp+fn))/2,tp/(tp+fp),tp/(tp+fn)],axis=-1)*100

def collect():
    raw={}
    stats=[]
    for seed in SEEDS:
        path=fetch(seed)
        if not path:return
        with tarfile.open(path) as bundle:
            log=json.load(bundle.extractfile("log.json"))
            assert [x["epoch"] for x in log]==list(range(11))
            for row in log[1:]:
                assert row["steps"]==101
                valid,cloud,matched,high,correct_high,correct,totalweight=row["counts"]
                assert 0<matched<=min(cloud,valid-cloud) and 0<high<valid
                stats.append([seed,row["epoch"],int(valid),int(matched),cloud/valid,high/valid,correct_high/high,correct/valid,totalweight/valid])
            for stage in (0,*STAGES):
                for mode in MODES if stage else ("before",):
                    filename=f"{mode}_{stage}.csv" if stage else "before.csv"
                    rows=list(csv.DictReader(io.StringIO(bundle.extractfile(filename).read().decode())))
                    assert len(rows)==1500
                    for index,(scene,region) in enumerate((("clear","full"),("cloud","cloud"),("cloud","full"))):
                        filtered={(r["roi"],r["date"]):tuple(int(r[k]) for k in ("tn","fp","fn","tp")) for r in rows if (r["scene"],r["region"])==(scene,region)}
                        assert len(filtered)==500
                        raw[seed,stage,mode,index]=filtered
                        if index<2:
                            measured=metrics(np.sum(list(filtered.values()),axis=0))[0]
                            assert abs(measured-log[stage]["scores"][mode][index])<1e-4
    with (BASE/"exposure.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","epoch","valid_pixels","matched_each","cloud_fraction","high_conf_fraction","high_conf_accuracy","all_teacher_accuracy","mean_probability_weight"])
        w.writerows(stats)
    print("Exposure means",np.mean(stats,axis=0))
    with (BASE/"metrics.csv").open("w",newline="") as f,(BASE/"effects.csv").open("w",newline="") as e:
        w=csv.writer(f)
        ew=csv.writer(e)
        w.writerow(["region","epoch","mode","seed","forest_iou","miou","precision","recall"])
        ew.writerow(["region","epoch","comparison","seed13","seed14","seed15","mean_pp","low","high"])
        for idx,label in enumerate(("clear_full","cloud_pixels","cloud_full")):
            ref=raw[13,0,"before",idx]
            for stage in (0,*STAGES):
                modes=MODES if stage else ("before",)
                by=defaultdict(lambda:np.zeros((len(modes),3,4)))
                for i,mode in enumerate(modes):
                    for j,seed in enumerate(SEEDS):
                        data=raw[seed,stage,mode,idx]
                        assert ref.keys()==data.keys()
                        for key,counts in data.items():
                            assert sum(counts[:2])==sum(ref[key][:2]) and sum(counts[2:])==sum(ref[key][2:])
                            by[key[0]][i,j]+=counts
                x=np.stack(list(by.values()))
                mean=metrics(x.sum(0))
                for i,mode in enumerate(modes):
                    for seed,row in zip(SEEDS,mean[i]):w.writerow([label,stage,mode,seed,*row])
                    w.writerow([label,stage,mode,"mean",*mean[i].mean(0)])
                    if idx<2 and stage in (0,1,10):print(label,stage,mode,mean[i].mean(0).round(3))
                if not stage:continue
                weights=np.random.default_rng(13).multinomial(len(x),[1/len(x)]*len(x),size=3000)
                boot=metrics((weights@x.reshape(len(x),-1)).reshape(-1,len(modes),3,4))[...,0].mean(2)
                for i,j in [(2,3),(4,1),(5,1),(4,0),(1,0),(5,0),(3,0)]:
                    d=mean[i,:,0]-mean[j,:,0]
                    ci=np.percentile(boot[:,i]-boot[:,j],[2.5,97.5])
                    ew.writerow([label,stage,modes[i]+" minus "+modes[j],*d,d.mean(),*ci])
                    if stage==10 and idx<2:print(label,modes[i],modes[j],d.round(3),round(d.mean(),3),ci.round(3))
if __name__=="__main__":
    collect()
