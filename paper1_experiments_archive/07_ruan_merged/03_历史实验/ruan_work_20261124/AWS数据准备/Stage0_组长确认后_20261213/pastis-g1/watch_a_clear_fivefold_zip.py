"""Download verified A clear_single runs and package five folds as CSV/JSON/ZIP."""
import csv,hashlib,io,json,math,statistics,subprocess,time,zipfile
import launch_g4 as l
from monitor_g4 import DELIVERY
l.HOSTS[2]=["-F","NUL","-o",f"UserKnownHostsFile={l.HOME}/.ssh/paper1-ondemand-08783d0a-known_hosts","-i",str(l.HOME/".ssh/paper1-v72-east-forest-key.pem"),"ubuntu@34.236.155.221"]
root="~/pastis-a-clear-single-20261215"
def fetch(path):
 return l.checked(l.ssh(2,f"cat {root}/{path}"),path)
for i in range(240):
 try: ready=b"FIVE_FOLDS_READY" in fetch("remaining.log")
 except (RuntimeError,OSError,subprocess.TimeoutExpired): ready=False
 if ready: break
 time.sleep(30)
else: raise TimeoutError("Five-fold receipt queue not yet complete")
raws={}
rows=[]
ids=set()
with zipfile.ZipFile(next(DELIVERY.glob("*纯晴空A组_五折结果与回执.zip"))) as previous:
 for f in range(1,6):
  n=f"fold{f}/single_day_result"
  raw,rec=fetch(n+".json"),fetch(n+".sha256.txt")
  assert hashlib.sha256(raw).hexdigest()==rec.decode().split()[0]
  old=json.loads(previous.read(f"fold{f}/A_test.json"))
  new=json.loads(raw)
  a=new["groups"]["A"]
  assert new["fold"]==f and new["patches"]==old["patches"]
  assert new["test_manifest_sha256"]==old["test_manifest_sha256"]
  assert a["frozen_weight"]==old["training"]
  patchids={x["patch_id"] for x in new["selected_frames"]}
  assert len(patchids)==new["patches"] and not ids.intersection(patchids)
  ids.update(patchids)
  cm=a["single_clear"]["confusion"]
  old_cm=old["views"]["clean"]["confusion"]
  assert [sum(x) for x in cm]==[sum(x) for x in old_cm]
  single=statistics.mean(cm[i][i]/(sum(cm[i])+sum(x[i] for x in cm)-cm[i][i]) for i in range(1,19) if sum(cm[i]))
  clean=old["views"]["clean"]["miou"]
  assert math.isclose(single,a["metrics"]["miou"]["single_clear"],abs_tol=1e-12)
  assert math.isclose(clean,a["metrics"]["miou"]["composite"],abs_tol=1e-12)
  rows.append((f,new["patches"],100*clean,100*single,100*(clean-single)))
  raws[n+".json"]=raw
  raws[n+".sha256.txt"]=rec
assert len(ids)==2433
with zipfile.ZipFile(next(DELIVERY.glob("*单日最晴图*结果与回执.zip"))) as previous:
 single1=json.loads(previous.read("single_day_result.json"))
 current=json.loads(raws["fold1/single_day_result.json"])
 assert single1["selected_frames"]==current["selected_frames"]
data=io.StringIO()
w=csv.writer(data)
w.writerow(["fold","patches","composite_miou_pct","single_clear_miou_pct","composite_minus_single_pp"])
for f,n,*v in rows: w.writerow([f,n,*[f"{x:.8f}" for x in v]])
cols=list(zip(*(r[2:] for r in rows)))
means=[statistics.mean(c) for c in cols]
w.writerow(["mean",2433,*[f"{m:.8f}" for m in means]])
w.writerow(["sample_sd","",*[f"{statistics.stdev(c):.8f}" for c in cols]])
raws["五折汇总.csv"]=data.getvalue().encode("utf-8-sig")
lines=["# PASTIS 纯晴空 A 组：单日最晴图五折补测","","冻结各折权重，零重训。共 2,433 个不重复地块；每季只取云量代理最低的一张。","各折使用原测试地块和同折归一化；五折均值为折等权汇总。","","| 折 | 地块 | 三日合成 mIoU | 单日最晴 mIoU | 降幅 |","|---|---:|---:|---:|---:|"]
for f,n,c,s,d in rows: lines.append(f"| {f} | {n} | {c:.2f}% | {s:.2f}% | {d:.2f} pp |")
lines.append(f"| 五折均值 | 2433 | {means[0]:.2f}% | {means[1]:.2f}% | {means[2]:.2f} pp |")
lines+=["","差值比较固定同一个 A 模型，仅变化输入条件。逐折原始结果及 S3 回读 SHA-256 见对应目录。"]
raws["README.md"]=(chr(10).join(lines)+chr(10)).encode()
out=DELIVERY/"给组长_PASTIS纯晴空A组_clear_single五折结果与回执.zip"
tmp=out.with_suffix(".tmp")
with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
 for n,b in raws.items(): z.writestr(n,b)
with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
tmp.replace(out)
print(out,chr(10).join(lines),sep=chr(10),flush=True)
