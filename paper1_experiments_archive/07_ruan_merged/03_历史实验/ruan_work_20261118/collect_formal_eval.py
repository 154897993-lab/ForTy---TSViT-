from pathlib import Path
import sys,json,hashlib,zipfile,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
base=Path(__file__).parent;local=base/'34_P2正式评估_20261118_v1';local.mkdir(exist_ok=True)
receipt_path='/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2/delivery_receipt.json'
r=s.run('cat '+receipt_path,check=False)
if r.returncode:raise RuntimeError(r.stderr.decode())
receipt=json.loads(r.stdout)
archive=base/'34_P2正式评估_20261118_v1.zip'
for attempt in range(3):
 try:
  s.download(receipt['archive'],archive);break
 except Exception:
  if attempt==2:raise
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(archive)==receipt['sha256']
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 checks=json.loads(z.read('SHA256SUMS.json'))
 for rel,h in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==h,rel
 for name in z.namelist():
  if name.endswith('/'):continue
  target=(local/name).resolve();assert target.is_relative_to(local.resolve());target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
(base/'34_服务器交付回执.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
g=Path('G:/第一篇论文')
result={'passed':True,'sha256':receipt['sha256'],'local_zip':str(archive),'local_readme':str(local/'00_正式评估交付说明.md'),'G_zip':None}
if g.is_dir():
 target=g/archive.name
 if target.exists():assert sha(target)==receipt['sha256']
 else:shutil.copy2(archive,target)
 assert sha(target)==receipt['sha256']
 gfolder=g/local.name
 if not gfolder.exists():shutil.copytree(local,gfolder)
 else:
  for rel,h in checks.items():assert sha(gfolder/rel)==h,rel
 result.update(G_zip=str(target),G_readme=str(gfolder/'00_正式评估交付说明.md'))
(base/'34_本地与G盘接收回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
