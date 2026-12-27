import csv, io, tarfile, hashlib, zipfile, json
from pathlib import Path
import numpy as np

def aggregate(blob,scene,region):
    observations={}
    for r in csv.DictReader(io.StringIO(blob.decode())):
        assert r["split"]=="valid"
        if (r["scene"],r["region"])==(scene,region):
            key=(r["roi"],r["date"])
            assert key not in observations
            observations[key]=[int(r[k]) for k in ("tn","fp","fn","tp")]
    assert len(observations)==500
    return observations

def metric(x):
    tn,fp,fn,tp=np.moveaxis(x,-1,0)
    iou=tp/(tp+fn+fp)
    return np.stack([iou,(iou+tn/(tn+fn+fp))/2,tp/(tp+fn),tp/(tp+fp)],axis=-1)*100

base=Path("factorial")
inputs={}
receipts=[]
with zipfile.ZipFile(next(Path(".").glob("FLAIR-HUB_三种子温和训练前后与S3回执.zip"))) as z:
    for seed in (13,14,15):
        path=base/f"seed{seed}.tar.gz"
        rec=(base/f"seed{seed}_receipt.txt").read_text()
        assert rec.split()[0]==hashlib.sha256(path.read_bytes()).hexdigest()
        receipts.append(rec)
        with tarfile.open(path) as tar:
            info=json.load(tar.extractfile("info.json"))
            assert info["seed"]==seed and info["steps"]==101 and info["lr"]==1e-5
            for name in ("archive_before","clean","ce","kl","mixed","archive_after"):
                inputs[seed,name]=tar.extractfile(name+".csv").read()
        for name in ("before","after"):
            inputs[seed,"A_"+name]=z.read(f"A/seed{seed}/valid_{name}.csv")
            assert inputs[seed,"archive_"+name]==z.read(f"CACstar/seed{seed}/valid_{name}.csv")
stages=list(dict.fromkeys(s for seed,s in inputs))
effects={"clean_minus_before":{"clean":1,"archive_before":-1},
         "ce_minus_clean":{"ce":1,"clean":-1},
         "kl_minus_clean":{"kl":1,"clean":-1},
         "add_kl_to_ce":{"mixed":1,"ce":-1},
         "add_ce_to_kl":{"mixed":1,"kl":-1},
         "interaction":{"mixed":1,"ce":-1,"kl":-1,"clean":1},
         "mixed_minus_clean":{"mixed":1,"clean":-1},
         "reproduce":{"mixed":1,"archive_after":-1},
         "before_gap":{"archive_before":1,"A_before":-1},
         "after_gap":{"archive_after":1,"A_after":-1},
         "A_change":{"A_after":1,"A_before":-1}}
with (base/"summary.csv").open("w",newline="") as f,(base/"effects.csv").open("w",newline="") as ef:
    w=csv.writer(f)
    ew=csv.writer(ef)
    w.writerow(["scene","stage","seed","forest_iou_pct","miou_pct","recall_pct","precision_pct"])
    ew.writerow(["scene","contrast","seed13_pp","seed14_pp","seed15_pp","average_pp","roi_ci_low","roi_ci_high"])
    for scene,region in [("clear","full"),("cloud","cloud_pixels")]:
        all_rows={k:aggregate(blob,scene,region) for k,blob in inputs.items()}
        ref=next(iter(all_rows.values()))
        rois=sorted(set(roi for roi,date in ref))
        positions={r:i for i,r in enumerate(rois)}
        x=np.zeros((len(rois),len(stages),3,4),dtype=np.float64)
        for (seed,stage),rows in all_rows.items():
            assert rows.keys()==ref.keys()
            for key,counts in rows.items():
                assert sum(counts[:2])==sum(ref[key][:2]) and sum(counts[2:])==sum(ref[key][2:])
                x[positions[key[0]],stages.index(stage),seed-13]+=counts
        metrics=metric(x.sum(axis=0))
        for stage,m in zip(stages,metrics):
            for seed,values in zip([13,14,15],m):w.writerow([scene,stage,seed,*values])
            w.writerow([scene,stage,"mean",*m.mean(axis=0)])
            print(scene,stage,m[:,0].round(3),m.mean(axis=0).round(3))
        rng=np.random.default_rng(20261217)
        boot=rng.multinomial(len(rois),np.full(len(rois),1/len(rois)),size=3000)
        samples=metric((boot@x.reshape(len(rois),-1)).reshape(-1,len(stages),3,4))[...,0].mean(axis=2)
        for contrast,weights in effects.items():
            coeff=np.array([weights.get(name,0) for name in stages])
            delta=coeff@metrics[:,:,0]
            ci=np.percentile(samples@coeff,[2.5,97.5])
            ew.writerow([scene,contrast,*delta,delta.mean(),*ci])
            print(scene,contrast,delta.round(3),round(delta.mean(),3),ci.round(3))
(base/"receipts.txt").write_text("".join(receipts))
