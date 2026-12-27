from pathlib import Path
import sys,json,hashlib,csv,io,collections
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'server_data_17128'))
from server_access import python
OUT=Path(r'G:\第一篇论文\27_高辉共同冻结待确认_20261117_v1')
OUT.mkdir(exist_ok=False)
data=json.loads(python(Path(__file__).parent/'inspect_batch_evidence_remote.py').stdout)
(OUT/'服务器batch证据快照.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
runs=collections.defaultdict(dict)
for r in data['records']:runs[Path(r['path']).parent.name][Path(r['path']).name]=r
pairs=[]
for name in sorted(runs):
 if '_b32_' not in name:continue
 other=name.replace('_b32_','_b8_')
 a=runs[name];b=runs[other];sa=a['run.json']['provenance']['source_sha256'];sb=b['run.json']['provenance']['source_sha256']
 ta=a['protocol.json']['training'];tb=b['protocol.json']['training']
 pairs.append(dict(group=a['run.json']['group'],batch32_run=name,batch8_run=other,
  training_differences={k:dict(batch32=ta.get(k),batch8=tb.get(k)) for k in set(ta)|set(tb) if ta.get(k)!=tb.get(k)},
  source_hash_differences={k:dict(batch32=sa.get(k),batch8=sb.get(k)) for k in set(sa)|set(sb) if sa.get(k)!=sb.get(k)},
  same_data=a['protocol.json']['data']==b['protocol.json']['data'],same_seed=a['run.json']['seed']==b['run.json']['seed'],
  same_initial_trunk=a['run.json']['provenance'].get('initial_trunk_sha256')==b['run.json']['provenance'].get('initial_trunk_sha256')))
assert len(pairs)==6
(OUT/'六组batch配置与源码逐项核对.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf-8')
summary=[]
for t in data['tables']:
 rows=list(csv.DictReader(io.StringIO(t['content'].lstrip('\ufeff'))))
 summary.append(dict(path=t['path'],sha256=t['sha256'],rows=len(rows),fields=list(rows[0]) if rows else []))
(OUT/'服务器对照表索引.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(pairs=pairs,tables=summary),ensure_ascii=False))
