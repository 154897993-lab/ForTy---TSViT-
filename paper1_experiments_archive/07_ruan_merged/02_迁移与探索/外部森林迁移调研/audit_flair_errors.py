"""Audit FLAIR classification errors from the archived confusion counts."""
from pathlib import Path
from statistics import mean
import csv,hashlib,io,zipfile,sys

groups=("A","DualSup","CACstar")
phase=("before","after")
bands=[(5,20),(20,40),(40,60),(60,80),(80,101)]
names=["全图","非云区","云区","配对晴空","配对云区"]
regions=["full","clear_pixels","cloud_pixels","paired_clear","paired_cloud"]

def metrics(rows):
    tn,fp,fn,tp=[sum(int(r[k]) for r in rows) for k in ("tn","fp","fn","tp")]
    n=tn+fp+fn+tp
    def rate(a,b):
        return 100*a/b if b else None
    pos=rate(tp,tp+fp+fn)
    neg=rate(tn,tn+fp+fn)
    return [len({r["roi"] for r in rows}),len(rows),n,rate(tp+fn,n),rate(tp+fp,n),pos,neg,
            (pos+neg)/2 if None not in (pos,neg) else None,rate(tp,tp+fp),rate(tp,tp+fn),rate(fp,tn+fp)]

def summarize(read,split,seeds,dest):
    header=["方法","种子","阶段","云覆盖率","评价区","ROI数","观测数","有效像素","森林真值占比","预测森林占比","森林IoU","非森林IoU","二类mIoU","森林精确率","森林召回率","非森林误报率"]
    out=[header]
    for group in groups:
        values={}
        for seed in seeds:
            prefix=f"{group}/seed{seed}/{split}_"
            hashes={url.split("/")[-1]:h for h,url in (line.split() for line in read(prefix+"receipt.txt").decode().splitlines())}
            for stage in phase:
                name=prefix+stage+".csv"
                body=read(name)
                assert hashlib.sha256(body).hexdigest()==hashes[name.split("/")[-1]]
                rows=list(csv.DictReader(io.StringIO(body.decode())))
                assert all(r["split"]==split and r["stage"]==stage and r["method"]==group and int(r["seed"])==seed for r in rows)
                assert len({(r["roi"],r["date"]) for r in rows if r["region"]=="full"})=={"valid":1000,"test":1500}[split]
                for low,high in [(0,5),(5,101)]+bands:
                    band=f"{low}–{min(100,high)}%"
                    for label,region in zip(names,regions):
                        if low==0 and region!="full":continue
                        sub=[r for r in rows if low<=100*float(r["cover"])<high and r["region"]==region and sum(int(r[k]) for k in ("tp","tn","fp","fn"))]
                        if not sub: continue
                        a=metrics(sub)
                        out.append([group,seed,stage,band,label,*a])
                        values.setdefault((stage,band,label),[]).append(a)
                        if low==5 and high==101 and region=="cloud_pixels":
                            print(group,seed,stage,[round(v,2) for v in a[3:]])
        for key,rows in values.items():
            assert len(rows)==len(seeds) and all(r[:4]==rows[0][:4] for r in rows)
            if len(seeds)>1:
                out.append([group,"均值",*key,*[mean(col) if None not in col else None for col in zip(*rows)]])
    with dest.open("w",newline="",encoding="utf-8-sig") as f:
        csv.writer(f).writerows([[round(v,5) if isinstance(v,float) else v for v in row] for row in out])

if __name__=="__main__":
    if len(sys.argv)==1:
        summarize(lambda name:(Path("review13")/name).read_bytes(),"valid",[13],Path("seed13_验证集误报与分档.csv"))
    else:
        for path in map(Path,sys.argv[1:]):
            with zipfile.ZipFile(path) as z:
                split="test" if "test_summary.csv" in z.namelist() else "valid"
                summarize(z.read,split,[13,14,15],path.with_suffix(".audit.csv"))
