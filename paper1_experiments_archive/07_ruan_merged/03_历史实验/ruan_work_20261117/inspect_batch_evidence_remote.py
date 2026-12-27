from pathlib import Path
import json,hashlib,os
root=Path('/root/autodl-tmp/paper1_forty_unet')
base=root/'results/sweep500_cloud_20261115'
items=[]
for parent,dirs,files in os.walk(base):
 dirs[:]=[d for d in dirs if d not in {'predictions','masks','__pycache__'}]
 for name in files:
  if name not in {'protocol.json','run.json'}:continue
  p=Path(parent)/name
  data=json.loads(p.read_text());prov=data.get('provenance',{})
  items.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    group=data.get('group'),seed=data.get('seed'),training=data.get('training'),data=data.get('data'),
    provenance=prov,sample_counts=data.get('sample_counts')))
comparison=root/'review/task123_complete_20261116/unified_evaluation/comparison_batch32_best.csv'
tables=[]
for p in comparison.parent.glob('*.csv'):
 tables.append(dict(path=str(p),content=p.read_text(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(dict(records=items,tables=tables,comparison_csv=comparison.read_text(),
 comparison_sha256=hashlib.sha256(comparison.read_bytes()).hexdigest()),ensure_ascii=False))
