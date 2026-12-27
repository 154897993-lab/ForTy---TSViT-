"""Evaluate two ForTy checkpoints on frozen FLAIR-HUB single-date observations."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flair_formal_train as flair
from flair_formal_stage import aws, digest
from forty_zero_forest_unet import ForestUNet

WEIGHTS = {
    "A13": "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098",
    "CACstar13": "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85",
}
NORM = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
MANIFEST = "953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
BANDS = ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"]
SEASONS = ["DJF","MAM","JJA","SON"]

def predict(models, image, date, mean, std):
    season = (int(date[4:6]) % 12) // 3
    h, w = image.shape[-2:]
    inputs = np.zeros((1, 40, (h+15)//16*16, (w+15)//16*16), dtype=np.float32)
    reflectance = np.clip(image.astype(np.float32) / 10000, 0, 1)
    z = (reflectance - mean[season,:,None,None]) / std[season,:,None,None]
    inputs[0, season*10:(season+1)*10, :h, :w] = np.where((image!=0).any(0), z, 0)
    tensor = torch.from_numpy(inputs).cuda()
    return {
        name: (model(tensor)[0, :, :h, :w].argmax(0) < 2).cpu().numpy()
        for name, model in models.items()
    }

def main():
    torch.set_num_threads(2)
    work = Path(__file__).resolve().parent
    out = work / "results"
    out.mkdir(exist_ok=True)
    assert digest(flair.MANIFEST) == MANIFEST
    assert digest(work / "norm_stats.json") == NORM
    norm = json.loads((work / "norm_stats.json").read_text(encoding="utf-8-sig"))
    assert norm["band_order"] == BANDS and norm["season_order"] == SEASONS
    mean, std = (np.asarray(norm[k], dtype=np.float32) for k in ("mean","std"))
    assert mean.shape == std.shape == (4, 10) and (std>0).all()
    models = {}
    for name, expected in WEIGHTS.items():
        ckpath = work / f"{name}.pt"
        assert digest(ckpath) == expected
        ck = torch.load(ckpath, map_location="cpu", weights_only=True)
        assert ck["seed"] == 20261113 and ck["provenance"]["norm_stats_sha256"] == NORM
        model = ForestUNet(**ck["model_config"])
        model.load_state_dict(ck["state_dict"], strict=True)
        models[name] = model.cuda().eval()
    source = json.loads(flair.MANIFEST.read_text())
    rows = [r for r in source["records"] if r["partition"]=="test"]
    pairs = {(p["roi"],p["cloud"]):p["clear"] for p in source["pairs"] if p["partition"]=="test"}
    assert len(rows) == len({(r["roi"],r["date"]) for r in rows}) == 1500
    assert sum(r["view"]=="clear" for r in rows) == 750 and len(pairs)==179
    totals = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    per = out / "per_observation.csv"
    print("CHECKPOINTS_VERIFIED", flush=True)
    with per.open("w", newline="") as f, torch.inference_mode():
        writer = csv.writer(f)
        writer.writerow(["model","roi","date","scene","region","tn","fp","fn","tp"])
        for i, r in enumerate(sorted(rows,key=lambda r:(r["roi"],r["date"])),1):
            roi, date, scene = (r[k] for k in ("roi","date","view"))
            y, dates, x, cloud, snow = flair.load("test",roi)
            t = dates[date]
            _, clear, cloudy, valid = flair.view(y,x[t],cloud[t],snow[t])
            assert valid.sum()==int(r["valid_px"])
            pred = predict(models,x[t],date,mean,std)
            regions = [("full",valid,pred),("clear_pixels",clear,pred),("cloud_pixels",cloudy,pred)]
            ref = pairs.get((roi,date))
            if ref:
                u = dates[ref]
                _, clear_ref, _, _ = flair.view(y,x[u],cloud[u],snow[u])
                common = cloudy & clear_ref
                regions.extend([("paired_cloud",common,pred),("paired_clear",common,predict(models,x[u],ref,mean,std))])
            for region, mask, predictions in regions:
                for name, binary in predictions.items():
                    v = np.bincount(2*y[mask]+binary[mask],minlength=4)
                    writer.writerow([name,roi,date,scene,region,*v.tolist()])
                    totals[name,scene,region] += np.r_[1,v]
            if i % 250 == 0:
                print("SCORED", i, flush=True)
    metrics = out / "summary.csv"
    with metrics.open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","scene","region","observations","tn","fp","fn","tp","forest_iou","miou","precision","recall"])
        for key, (n,tn,fp,fn,tp) in sorted(totals.items()):
            fg = tp/(tp+fp+fn) if tp+fp+fn else 0
            bg = tn/(tn+fp+fn) if tn+fp+fn else 0
            writer.writerow([*key,n,tn,fp,fn,tp,fg,(fg+bg)/2,tp/(tp+fp) if tp+fp else 0,tp/(tp+fn) if tp+fn else 0])
    protocol = out / "protocol.json"
    protocol.write_text(json.dumps(dict(weight_sha256=WEIGHTS,norm_sha256=NORM,manifest_sha256=MANIFEST,
        training_steps=0, input="actual acquisition season only; remaining seasons and spatial padding are zero after normalization",
        prediction="argmax of original eight logits; natural and planted are forest; tree crops and remaining classes nonforest",
        band_order=BANDS, reflectance="FLAIR DN divided by 10000 then clipped to [0,1]"),indent=2))
    tag = f"{flair.ROOT.rsplit('/',1)[0]}/forty-zero-shot-seed13-v1/{MANIFEST}"
    receipt = out / "s3_receipt.txt"
    flair.publish([per, metrics, protocol, Path(__file__).resolve(), work/"forty_zero_forest_unet.py",work/"norm_stats.json"],tag,receipt)
    assert aws("s3","cp",f"{tag}/{receipt.name}","-","--only-show-errors")==receipt.read_bytes()
    print(metrics.read_text())
    print("ZERO_SHOT_S3_VERIFIED",tag,flush=True)

if __name__ == "__main__":
    main()
