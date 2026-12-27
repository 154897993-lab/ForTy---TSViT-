from pathlib import Path
import sys,json,hashlib,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'server_data_17128'))
from server_access import upload,run
p=Path(r'G:\第一篇论文\25_训练池统计先行交付_20261117_v1.zip')
digest=hashlib.sha256(p.read_bytes()).hexdigest()
remote='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_population_20261117_v1/'+p.name
upload(p,remote+'.incoming')
code='''from pathlib import Path
import hashlib,json,zipfile
p=Path(REMOTE);q=Path(str(p)+'.incoming')
assert hashlib.sha256(q.read_bytes()).hexdigest()==DIGEST
with zipfile.ZipFile(q) as z:
 assert z.testzip() is None
 checks=json.loads(z.read('SHA256SUMS.json'))
 for name,digest in checks.items(): assert hashlib.sha256(z.read(name)).hexdigest()==digest
q.replace(p)
print(json.dumps(dict(path=str(p),sha256=DIGEST,verified=True)))
'''.replace('REMOTE',repr(remote)).replace('DIGEST',repr(digest))
response=run('/root/miniconda3/bin/python -',code.encode('utf-8'))
proof=json.loads(response.stdout)
(p.parent/(p.stem+'_服务器回执.json')).write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(proof,ensure_ascii=False))
