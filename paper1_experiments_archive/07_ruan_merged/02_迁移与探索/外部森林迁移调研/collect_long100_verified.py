import csv,io,zipfile,statistics,json,subprocess,time,hashlib,sys
from pathlib import Path
sha="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
base="s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/long100-v1/"+sha
work=Path("long100_summary")
work.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def fetch(url):
    return subprocess.check_output(["aws","s3","cp",url,"-","--only-show-errors"],stderr=subprocess.PIPE,timeout=90)
def read_run(g,s):
    key=f"{g}/seed{s}"
    dest=work/key
    dest.mkdir(parents=True,exist_ok=True)
    tag=f"{base}/{key}"
    raw=fetch(tag+"/valid_receipt.txt")
    files={}
    for line in raw.decode().splitlines():
        h,url=line.split()
        name=url.split("/")[-1]
        assert url==tag+"/"+name and name in ("flair_long100.py","long100_original.py","curve.json","checkpoint.pt","valid_before.csv","valid_after.csv")
        b=fetch(url)
        assert digest(b)==h
        if name!="checkpoint.pt": files[name]=b
    assert len(files)==4 and len(raw.splitlines())==5
    files["valid_receipt.txt"]=raw
    curve=json.loads(files["curve.json"])
    assert [r["epoch"] for r in curve]==list(range(1,101))
    best=max((r for r in curve if "metric" in r),key=lambda r:r["metric"])
    scores=[]
    for stage in ["before","after"]:
        rows=list(csv.DictReader(io.StringIO(files[f"valid_{stage}.csv"].decode())))
        assert all(r["split"]=="valid" and r["method"]==g and int(r["seed"])==s and r["stage"]==stage for r in rows)
        for scene,region in [("clear","full"),("cloud","cloud_pixels")]:
            sub=[r for r in rows if r["scene"]==scene and r["region"]==region]
            assert len(sub)==len(set((r["roi"],r["date"]) for r in sub))==500
            tp,fp,fn=[sum(int(r[k]) for r in sub) for k in ["tp","fp","fn"]]
            scores.append(100*tp/(tp+fp+fn))
    assert abs(scores[0]-100*best["clear"])<1e-7 and abs(scores[1]-100*best["cloud"])<1e-7
    for n,b in files.items():(dest/n).write_bytes(b)
    a,b,c,d=scores
    print("CHECKED",key,best["epoch"],scores,flush=True)
    return [g,s,best["epoch"],a,c,c-a,b,d,d-b]
groups=["A","DualSup","CACstar"]
pending=[(g,s) for s in [13,14,15] for g in groups]
done={}
for i in range(250):
    for pair in pending.copy():
        try:done[pair]=read_run(*pair)
        except (subprocess.SubprocessError,OSError):continue
        pending.remove(pair)
    if not pending:break
    time.sleep(90)
assert not pending,pending
out=work/"summary.csv"
with out.open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["方法","种子","最佳轮次","晴空前_%","晴空后_%","晴空变化_pp","云区前_%","云区后_%","云区变化_pp"])
    for g in groups:
        rows=[done[g,s] for s in [13,14,15]]
        for r in rows:w.writerow(r[:3]+[round(v,6) for v in r[3:]])
        for label,fn in [("均值",statistics.mean),("样本标准差",statistics.stdev)]:
            w.writerow([g,label,""]+[round(fn(col),6) for col in list(zip(*rows))[3:]])
(work/"README.txt").write_text("""FLAIR-HUB 外部森林验证集 | 100+1 轮 | seed 13、14、15
summary.csv 为逐种子及三种子统计。森林 IoU 按区域累积 TP / (TP+FP+FN)，晴空取 500 条晴空场景全图，云区取 500 条有云场景中云概率至少 60 的有效像素。变化为微调后减微调前。
每 5 轮验证，晴空和云区森林 IoU 等权选优。AdamW 从 0.001 余弦降到 0.00001。选中权重后用 1210 个训练配对以 0.00001 追加 1 轮，A 仅使用晴空侧。三种子共享验证划分，标准差描述初始化等随机性。选权重与前后对比共用验证集，不能视为独立测试结论。
各目录含曲线、原始混淆计数和 S3 回执。权重留在回执所列 S3 地址。部分 seed13 的脚本回执对应当时的队列限制入口，实际训练源码见根目录。
清单 SHA-256 """+sha,encoding="utf-8")
src=Path("long100_original.py").read_bytes()
assert digest(src)=="bfe2557435e3d6731258c6930e44111afe78f90a73907d23766e9ded1c4e917d"
(work/"training.py").write_bytes(src)
(work/"verify.py").write_bytes(Path(__file__).read_bytes())
z=Path("FLAIR_long100_3seeds.zip")
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as f:
    for p in sorted(work.rglob("*")):
        if p.is_file(): f.write(p,p.relative_to(work))
with zipfile.ZipFile(z) as f: assert f.testzip() is None
url=base+"/summary/"+z.name
subprocess.run(["aws","s3","cp",str(z),url,"--only-show-errors"],check=True)
assert digest(z.read_bytes())==digest(fetch(url))
print("ZIP_VERIFIED",digest(z.read_bytes()),url)
