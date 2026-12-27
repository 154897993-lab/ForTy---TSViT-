from collect_adaptive10 import *
import sys
remote=r"""
import csv,collections
from pathlib import Path
import numpy as np
base=Path('zero_input_audit')
assert 'ALL_DONE' in Path('zeroAudit.log').read_text()
data=collections.defaultdict(lambda: np.zeros(4,dtype=np.int64))
keys=collections.Counter()
with (base/'observations.csv').open() as f:
 for r in csv.DictReader(f):
  k=tuple(r[n] for n in ('split','model','input','decode'))
  data[k]+=[int(r[n]) for n in ('tn','fp','fn','tp')]
  keys[k]+=1
assert len(data)==72
for r in csv.DictReader((base/'summary.csv').open()):
 k=tuple(r[n] for n in ('split','model','input','decode'))
 assert keys[k]=={'valid':500,'test':750}[k[0]]
 tn,fp,fn,tp=data[k]
 assert tuple(data[k])==tuple(int(r[n]) for n in ('tn','fp','fn','tp'))
 assert abs(float(r['forest_iou'])-tp/(tp+fp+fn))<1e-12
print('RECOMPUTED_OK')
"""
subprocess.run(SSH+["cd ~/flair-direct-seed13 && .venv/bin/python -"],input=remote.encode(),check=True,timeout=30)
b=subprocess.check_output(SSH+["cd ~/flair-direct-seed13 && tar czf - zero_input_audit/summary.csv zero_input_audit/s3_receipt.txt zeroAudit.log"],timeout=45)
with tarfile.open(fileobj=io.BytesIO(b)) as f:f.extractall(filter='data')
r=list(csv.DictReader(open('zero_input_audit/summary.csv')))
for p in Path('.').glob('ForTy*.zip'):
    with zipfile.ZipFile(p) as candidate:
        if 'same_samples_input_comparison.csv' in candidate.namelist():
            z=zipfile.ZipFile(p)
            break
else:raise FileNotFoundError("previous comparison")
old=[x for x in csv.DictReader(z.read('same_samples_input_comparison.csv').decode('utf-8-sig').splitlines()) if x['scene']=='clear' and x['region']=='full']
for x in old:
 row=next(y for y in r if (y['split'],y['model'],y['input'],y['decode'])==('test',x['model'],'single' if x['input']=='single' else 'nearest','argmax8'))
 print('replay delta pp',x['model'],x['input'],round(abs(float(row['forest_iou'])-float(x['forest_iou']))*100,5))
print('OLD_REPRODUCED')
for split in ('valid','test'):
 for m in ('A','CAC'):
  for inp in ('single','nearest','clear_context'):
   for dec in ('argmax8','binary_sum'):
    a=[x for x in r if x['split']==split and x['model'].startswith(m) and x['input']==inp and x['decode']==dec]
    print(split,m,inp,dec,*np.mean([[float(x[k])*100 for k in ('forest_iou','precision','recall')] for x in a],axis=0).round(2))
