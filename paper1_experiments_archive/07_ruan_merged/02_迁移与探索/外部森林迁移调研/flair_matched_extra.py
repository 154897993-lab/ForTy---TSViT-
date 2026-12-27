"""Matched supplemental clear/cloud dates for source-only ForTy inference."""
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HOME_RUN = Path.cwd()
sys.path[:0] = [str(HOME_RUN), str(HOME_RUN / "forty-zero")]
import flair_formal_train as f
import forty_zero_flair as source
from flair_formal_stage import aws, digest
from forty_zero_forest_unet import ForestUNet

def season(day):
    return (int(day[4:6]) % 12) // 3

def distance(a, b):
    return abs((datetime.strptime(a, "%Y%m%d") - datetime.strptime(b, "%Y%m%d")).days)

def predict(model, target, day, extra, mean, std):
    h,w = target.shape[-2:]
    image = np.zeros((1,40,(h+15)//16*16,(w+15)//16*16),dtype=np.float32)
    for date, raw in [(day,target)] + extra:
        i = season(date)
        z = (np.clip(raw.astype(np.float32)/10000,0,1)-mean[i,:,None,None])/std[i,:,None,None]
        image[0,i*10:i*10+10,:h,:w] = np.where((raw!=0).any(0),z,0)
    return (model(torch.from_numpy(image).cuda())[0,:,:h,:w].argmax(0)<2).cpu().numpy()

def main():
    out = Path("matched-extra")
    out.mkdir(exist_ok=True)
    manifest = json.loads(f.MANIFEST.read_text())
    assert digest(f.MANIFEST)==source.MANIFEST
    weights_by_seed = json.loads(Path("matched_weight_hashes.json").read_text())
    normfile = Path("forty-zero/norm_stats.json")
    assert digest(normfile)==source.NORM
    norm = json.loads(normfile.read_text(encoding="utf-8-sig"))
    mean,std=(np.asarray(norm[k],dtype=np.float32) for k in ("mean","std"))
    torch.set_num_threads(2)
    cohorts=defaultdict(list)
    for row in sorted(manifest["records"],key=lambda r:(r["roi"],r["date"])):
        if row["partition"]=="test":
            cohorts[row["roi"]].append(row)
    pairs=[]
    candidates=0
    for roi,rows in cohorts.items():
        y,dates,x,c,s=f.load("test",roi)
        clear=[r["date"] for r in rows if r["view"]=="clear"]
        cloud=[r["date"] for r in rows if r["view"]=="cloud"]
        for day in cloud:
            eligible=[(a,b) for a in clear for b in cloud if
                      season(a)==season(b)!=season(day) and distance(a,b)<=30
                      and max(distance(a,day),distance(b,day))<=365]
            if not eligible:continue
            candidates+=1
            a,b=min(eligible,key=lambda p:(distance(*p),sum(distance(q,day) for q in p),p))
            t,i,j=(dates[q] for q in (day,a,b))
            _,_,target_cloud,_=f.view(y,x[t],c[t],s[t])
            _,visible,_,_=f.view(y,x[i],c[i],s[i])
            _,_,obscured,_=f.view(y,x[j],c[j],s[j])
            common=target_cloud & visible & obscured
            if common.any():pairs.append((roi,day,a,b))
    if not pairs: raise RuntimeError("No eligible matched pixels")
    print("COHORT",candidates,len(pairs),len({p[0] for p in pairs}),flush=True)
    per=out/"matched_pixels.csv"
    totals=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    with per.open("w",newline="") as file,torch.inference_mode():
        w=csv.writer(file)
        w.writerow(["model","roi","target","clear_extra","cloud_extra","input","tn","fp","fn","tp"])
        for folder, weights in weights_by_seed.items():
            for name, sha in weights.items():
                path=Path(folder)/f"{name}.pt"
                assert digest(path)==sha
                ck=torch.load(path,map_location="cpu",weights_only=True)
                assert ck["provenance"]["norm_stats_sha256"]==source.NORM
                model=ForestUNet(**ck["model_config"]).cuda().eval()
                model.load_state_dict(ck["state_dict"],strict=True)
                for roi,day,a,b in pairs:
                    y,dates,x,c,s=f.load("test",roi)
                    t,i,j=(dates[q] for q in (day,a,b))
                    _,_,target_cloud,_=f.view(y,x[t],c[t],s[t])
                    _,visible,_,_=f.view(y,x[i],c[i],s[i])
                    _,_,obscured,_=f.view(y,x[j],c[j],s[j])
                    ok=target_cloud & visible & obscured
                    for view,extra in (("single",[]),("clear_extra",[(a,x[i])]),("cloud_extra",[(b,x[j])])):
                        p=predict(model,x[t],day,extra,mean,std)
                        v=np.bincount(2*y[ok]+p[ok],minlength=4)
                        totals[name,view]+=v
                        w.writerow([name,roi,day,a,b,view,*v.tolist()])
    summary=out/"summary.csv"
    with summary.open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(["model","input","tn","fp","fn","tp","forest_iou","miou","forest_recall"])
        for (name,view),(tn,fp,fn,tp) in sorted(totals.items()):
            fg=tp/(tp+fp+fn)
            bg=tn/(tn+fp+fn)
            w.writerow([name,view,tn,fp,fn,tp,fg,(fg+bg)/2,tp/(tp+fn)])
    metadata=out/"protocol.json"
    metadata.write_text(json.dumps(dict(manifest_sha256=source.MANIFEST,weights=weights_by_seed,available_target_dates=candidates,
        target_dates=len(pairs),roi_count=len({p[0] for p in pairs}),extra_gap_days=30,
        valid_pixels="target cloud AND supplemental clear on clear date AND supplemental cloud on cloud date",
        training_steps=0),indent=2))
    tag=f"{f.ROOT.rsplit('/',1)[0]}/forty-matched-extra-v1/{source.MANIFEST}"
    receipt=out/"s3_receipt.txt"
    f.publish([per,summary,metadata,Path(__file__)],tag,receipt)
    assert aws("s3","cp",f"{tag}/{receipt.name}","-","--only-show-errors")==receipt.read_bytes()
    print(summary.read_text(),flush=True)
    print("MATCHED_S3_VERIFIED",flush=True)

if __name__=="__main__":
    main()
