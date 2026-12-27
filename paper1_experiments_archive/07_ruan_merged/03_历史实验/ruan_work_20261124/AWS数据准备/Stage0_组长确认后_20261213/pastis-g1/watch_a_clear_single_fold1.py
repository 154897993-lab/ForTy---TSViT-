import hashlib,json,subprocess,time,zipfile
import launch_g4 as l
from monitor_g4 import DELIVERY
l.HOSTS[2]=["-F","NUL","-o",f"UserKnownHostsFile={l.HOME}/.ssh/paper1-ondemand-08783d0a-known_hosts","-i",str(l.HOME/".ssh/paper1-v72-east-forest-key.pem"),"ubuntu@34.236.155.221"]
base="~/pastis-a-clear-single-20261215/fold1/"
def fetch(n):
 return l.checked(l.ssh(2,"cat "+base+n),n)
for _ in range(250):
 try:
  receipt=fetch("single_day_result.sha256.txt")
  data=fetch("single_day_result.json")
  break
 except (RuntimeError,OSError,subprocess.TimeoutExpired):
  time.sleep(15)
else:
 raise TimeoutError("Fold 1 receipt not yet available")
assert hashlib.sha256(data).hexdigest()==receipt.split()[0].decode()
j=json.loads(data)
assert j["fold"]==1 and j["patches"]==496
with zipfile.ZipFile(next(DELIVERY.glob("*单日最晴图*结果与回执.zip"))) as z:
 old=json.loads(z.read("single_day_result.json"))
assert (j["test_manifest_sha256"],j["selected_frames"],j["source_etag"])==(old["test_manifest_sha256"],old["selected_frames"],old["source_etag"])
a=j["groups"]["A"]["metrics"]["miou"]
lines=["# PASTIS Fold 1：纯晴空 A 组 clear_single","", "同一批 496 个地块，每季单张最晴图，冻结权重，仅前向推理。","",
  "| 模型 | 三日合成 mIoU | 单日最晴 mIoU | 合成减单日 |","|---|---:|---:|---:|"]
for g,d in [("A",a)]+[(n,old["groups"][n]["metrics"]["miou"]) for n in ("CACstar","DualSup")]:
 lines.append(f"| {g} | {d['composite']:.2%} | {d['single_clear']:.2%} | {d['composite_to_single_drop_pp']:.2f} pp |")
lines+=["","同一单日输入下的模型差值（A 减对照）："]
for n in ("CACstar","DualSup"):
 m=old["groups"][n]["metrics"]["miou"]
 lines.append(f"- A − {n}：{100*(a['single_clear']-m['single_clear']):+.2f} pp")
lines+=["","结果 S3 回读回执：",receipt.decode().strip()]
out=DELIVERY/"给组长_PASTIS_Fold1纯晴空A组_clear_single结果与回执.zip"
tmp=out.with_suffix(".tmp")
with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
 z.writestr("README.md",chr(10).join(lines)+chr(10))
 z.writestr("single_day_result.json",data)
 z.writestr("single_day_result.sha256.txt",receipt)
with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
tmp.replace(out)
print(out,chr(10).join(lines),sep=chr(10),flush=True)
