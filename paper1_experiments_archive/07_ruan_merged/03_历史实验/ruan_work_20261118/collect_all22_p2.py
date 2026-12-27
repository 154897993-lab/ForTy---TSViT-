from pathlib import Path
import json,sys,zipfile,hashlib,shutil
sys.path.insert(0,str(Path(__file__).parent));import s3_server_gateway as s
base=Path(__file__).parent;folder=base/'36_P2全22项统一评估与交接_20261118_v1'
r=s.run('cat /root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1/final_delivery_receipt.json',check=False)
if r.returncode:raise RuntimeError(r.stderr.decode())
receipt=json.loads(r.stdout);archive=base/'36_P2全22项统一评估与交接_20261118_v1.zip'
for attempt in range(3):
 try:s.download(receipt['archive'],archive);break
 except Exception:
  if attempt==2:raise
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(archive)==receipt['sha256']
folder.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 checks=json.loads(z.read('SHA256SUMS.json'))
 for rel,h in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==h,rel
 for name in z.namelist():
  if name.endswith('/'):continue
  p=(folder/name).resolve();assert p.is_relative_to(folder.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
g=Path('G:/第一篇论文');result={'status':'PASS','archive':str(archive),'readme':str(folder/'00_给阮与高辉_全22项交付说明.md'),'G_archive':None,'sha256':receipt['sha256'],'bytes':receipt['bytes'],'evaluation':receipt['evaluation'],'gates':receipt['gates']}
if g.is_dir():
 target=g/archive.name
 if target.exists():assert sha(target)==receipt['sha256']
 else:shutil.copy2(archive,target)
 assert sha(target)==receipt['sha256']
 dest=g/folder.name
 if not dest.exists():shutil.copytree(folder,dest)
 else:
  for rel,h in checks.items():assert sha(dest/rel)==h
 result.update(G_archive=str(target),G_readme=str(dest/'00_给阮与高辉_全22项交付说明.md'))
(base/'36_接收与交付回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(base/'LATEST_论文一P2交付位置.md').write_text('当前最新交付为36号全22项统一评估包。训练22/22，评估22/22；是否进入全量按门槛与组长决定。\n\n'+str(result)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
