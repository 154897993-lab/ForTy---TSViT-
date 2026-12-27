"""Frozen weights, paired external data only. Run from ~/eu18."""
import os, time, json, io, fcntl, traceback, shutil, collections, concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18'
os.chdir(root)
out=root/'idea224_seasons'
out.mkdir(exist_ok=True)
lock=open(out/'gpu.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ps=json.load(open('strict_main_final/plan.json'))
g={r[0]:r[2] for r in map(json.loads,open('strict_main_gcs/progress.jsonl')) if r[1]=='ok' and Path('strict_main_with_gcs/'+r[0]+'.json').exists()}
g={k:v for k,v in g.items() if k not in json.load(open('todo467.json')) or k in ['0028922','0029283']}
sites={**ps,**g}
assert len(sites)==224
print(len(sites),sum(len(r['rows']) for r in sites.values()),sum(len(r['inputs']) for r in sites.values()),len(set(r['group'] for r in sites.values())),collections.Counter(len(set(a['season'] for a in r['rows'])) for r in sites.values()))
M=[json.loads((Path('strict_main_final' if k in ps else 'strict_main_with_gcs')/(k+'.json')).read_bytes())['metrics'] for k in sites]
order=list(json.load(open('zero_v1/weights.json')))

import eu_eval as e
torch=e.E.torch
torch.set_num_threads(1)
e.out=out
assert e.sha('\n'.join(sorted(sites)).encode())=='25759b588fd0dee57ac0ce97a5c5fae65c30053235d2a0890f2b46c59089d47e'
assert sum(len(x['rows']) for x in sites.values())==814 and sum(len(x['inputs']) for x in sites.values())==1710
assert order==e.names==[name+str(seed) for seed in [13,14,15] for name in ['A','CACstar','DualSup']]
weights=(root/'zero_v1/weights.json').read_bytes()
for k,(p,h,_,_) in json.loads(weights).items():
 assert e.sha(Path(p).read_bytes())==h and not e.E.M[k].training
 e.E.M[k].requires_grad_(False)
assert len(set(v[1] for v in json.loads(weights).values()))==9
def js(obj):return json.dumps(obj,sort_keys=True).encode()
def atomic(path,b):
 tmp=path.with_suffix('.part')
 tmp.write_bytes(b);tmp.replace(path)
plan=js(sites)
for name,buf in [('plan.json',plan),('weights.json',weights),('season224.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
 if (out/name).exists():assert (out/name).read_bytes()==buf
 atomic(out/name,buf);e.put(name,buf)
print('FROZEN',e.sha(plan),torch.cuda.get_device_name(),flush=True)
ref=dict(zip(sites,M))
offs={}
for k,r in sites.items():
 meta=json.loads(((root/('strict_main_final' if k in ps else 'strict_main_with_gcs'))/(k+'.json')).read_bytes())
 for d,(_,_,url) in r['inputs'].items():
  h=meta['offsets'][d];assert offs.setdefault(url,h)==h
e.offset=lambda url:offs[url]
def fetch(k):
 for attempt in range(3):
  try:return e.load(sites[k])
  except Exception:
   if attempt==2:raise
   time.sleep(3)

import csv,zipfile
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];base=[row['clear'][s] for s in e.K]
 records=[]
 for u in sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])):
  i=e.K.index(u['season'])
  cloud=np.isin(masks[u['cloud']],[8,9,10])
  t=y[cloud]>0
  data=dict(season=i,cloud=u['cloud'],clear=u['clear'])
  for condition in ['cloud','clear']:
   q=base.copy();q[i]=u[condition]
   x=np.stack([ims[d] for d in q])
   # All variants in B=4, first item untouched, next three remove one auxiliary season.
   a=np.repeat(x[None],4,axis=0)
   other=[s for s in range(4) if s!=i]
   for j,s in enumerate(other):a[j+1,s]=0
   z=e.E.predict(np.stack([e.E.pad(v.reshape(40,264,264)) for v in a]))[:,:,:264,:264][:,:,cloud]
   tp=(z&t).sum(2)
   res=np.stack([tp,z.sum(2)-tp,t.sum()-tp,np.full((9,4),t.size)],axis=-1)
   data[condition+'_metrics']={str(s):res[:,j].tolist() for j,s in enumerate([-1]+other)}
  records.append(data)
 blob=js(records);rr=e.put('counts/'+k+'.json',blob)
 assert e.sha(e.s3.get_object(Bucket=e.B,Key=rr[0])['Body'].read())==rr[2]
 atomic(out/(k+'.json'),blob);atomic(out/(k+'.receipt'),js(rr))
 print('ABLATED',k,len(records),time.strftime('%H:%M:%S'),flush=True)
todo=[s for s in sites if not (out/(s+'.receipt')).exists()]
with cf.ThreadPoolExecutor(3) as reader:
 jobs={}
 for j,k in enumerate(todo):
  for s in todo[j:j+4]:
   if s not in jobs:jobs[s]=reader.submit(fetch,s)
  run(k,jobs.pop(k).result())
receipts={k:json.loads((out/(k+'.receipt')).read_bytes()) for k in sites}
rows={k:json.loads((out/(k+'.json')).read_bytes()) for k in sites}
assert sum(map(len,rows.values()))==814
summary=io.StringIO();w=csv.writer(summary)
w.writerow(['removed','pairs','sites','condition','method','control_F1','removed_F1','delta_pp'])
def f(a):
 t,p,n,_=a.T
 return np.mean(200*t/(2*t+p+n))
for j in range(4):
 selected=[(k,r) for k,rs in rows.items() for r in rs if r['season']!=j]
 for mode in ['cloud_metrics','clear_metrics']:
  a,b=[np.sum([r[mode][idx] for k,r in selected],axis=0) for idx in ['-1',str(j)]]
  for m,name in enumerate(['A','CACstar','DualSup']):
   x,y=f(a[m::3]),f(b[m::3]);w.writerow([e.K[j],len(selected),len(set(k for k,r in selected)),mode,name,x,y,y-x])
print(summary.getvalue(),flush=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('seasons.csv',summary.getvalue());z.writestr('weights.json',weights);z.writestr('counts.json',js(rows));z.writestr('s3_receipts.json',js(receipts));z.write(Path(__file__),'season224.py')
rc=e.put('seasons.zip',buf.getvalue())
atomic(out/'seasons.zip',buf.getvalue());atomic(out/'seasons_receipt.json',js(rc))
print('SEASONS_DONE',rc,flush=True)
