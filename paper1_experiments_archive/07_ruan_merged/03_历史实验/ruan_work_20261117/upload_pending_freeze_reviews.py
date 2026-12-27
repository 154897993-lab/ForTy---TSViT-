from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'server_data_17128'))
from server_access import run,upload
root=Path(r'G:\第一篇论文')
remote='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_review_pending_20261117'
run('/root/miniconda3/bin/python -',('from pathlib import Path\np=Path('+repr(remote)+')\nassert p.parent.is_dir()\np.mkdir(exist_ok=True)\n').encode())
for stem in ['26_正式冻结续办核验_20261117_v1','27_高辉共同冻结待确认_20261117_v1']:
 p=root/(stem+'.zip');digest=hashlib.sha256(p.read_bytes()).hexdigest();dest=remote+'/'+p.name
 upload(p,dest+'.incoming')
 code='''from pathlib import Path
import hashlib,json,zipfile
p=Path(DEST);q=Path(str(p)+'.incoming')
assert hashlib.sha256(q.read_bytes()).hexdigest()==DIGEST
if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==DIGEST
with zipfile.ZipFile(q) as z:
 assert z.testzip() is None
 for name,digest in json.loads(z.read('SHA256SUMS.json')).items():
  assert hashlib.sha256(z.read(name)).hexdigest()==digest
q.replace(p)
print(json.dumps(dict(server_file=str(p),sha256=DIGEST,verified=True)))
'''.replace('DEST',repr(dest)).replace('DIGEST',repr(digest))
 receipt=json.loads(run('/root/miniconda3/bin/python -',code.encode()).stdout)
 (root/(stem+'_服务器回执.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(receipt,ensure_ascii=False),flush=True)
