"""Frozen weights, paired external data only. Run from ~/eu18."""
import os, time, json, io, fcntl, traceback, shutil, collections, concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18'
os.chdir(root)
out=root/'idea224_mask'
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
for name,buf in [('plan.json',plan),('weights.json',weights),('mask224.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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

while not (root/'idea224_seasons/seasons_receipt.json').exists():time.sleep(4)
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];base=[row['clear'][s] for s in e.K]
 records=[]
 for u in sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])):
  i=e.K.index(u['season'])
  cloud=np.isin(masks[u['cloud']],[8,9,10]);assert .1<=cloud.mean()<=.75
  q=base.copy();q[i]=u['cloud']
  x=np.stack([ims[d] for d in q])
  a=np.repeat(x[None],4,axis=0)
  a[1,i,:,cloud]=0
  a[2,i]=0
  shadow=masks[u['cloud']]==3
  a[3,i,:,cloud|shadow]=0
  z=e.E.predict(np.stack([e.E.pad(v.reshape(40,264,264)) for v in a]))[:,:,:264,:264]
  rec=dict(season=i,cloud=u['cloud'],clear=u['clear'])
  for mode,mask in [('covered',cloud),('cloudy',np.ones_like(cloud))]:
   t=y[mask]>0; zz=z[:,:,mask]
   tp=(zz&t).sum(2)
   rec[mode]=np.stack([tp,zz.sum(2)-tp,t.sum()-tp,np.full((9,4),t.size)],axis=-1).tolist()
  records.append(rec)
 blob=js(records);rr=e.put('counts/'+k+'.json',blob)
 assert e.sha(e.s3.get_object(Bucket=e.B,Key=rr[0])['Body'].read())==rr[2]
 atomic(out/(k+'.json'),blob);atomic(out/(k+'.receipt'),js(rr))
 print('MASKED',k,len(records),time.strftime('%H:%M:%S'),flush=True)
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
w.writerow(['slice','variant','method','F1','delta_vs_same_A','lo','hi','change_vs_own_raw','change_lo','change_hi'])
def f(a):
 t,p,n,_=a.T
 return np.mean(200*t/(2*t+p+n))

G=sorted(set(r['group'] for r in sites.values()))
summarywriter=w
w=np.random.default_rng(13).multinomial(len(G),np.ones(len(G))/len(G),size=5000).astype(float)
for mode in ['cloudy','covered']:
 counts=np.zeros((len(G),9,4,4),float)
 for k,rs in rows.items(): counts[G.index(sites[k]['group'])]+=np.sum([r[mode] for r in rs],axis=0)
 x=np.vstack([np.ones((1,len(G))),w])@counts.reshape(len(G),-1)
 t,p,n,v=np.moveaxis(x.reshape(-1,3,3,4,4),-1,0)
 sc=(200*t/(2*t+p+n)).mean(1)
 for j,tag in enumerate(['raw','mask','drop_season','mask_shadow']):
  for m,name in enumerate(['A','CACstar','DualSup']):
   delta=sc[:,m,j]-sc[:,0,j];diff=sc[:,m,j]-sc[:,m,0]
   wri=[mode,tag,name,sc[0,m,j],delta[0],*np.percentile(delta[1:],[2.5,97.5]),diff[0],*np.percentile(diff[1:],[2.5,97.5])]
   summarywriter.writerow(wri)
print(summary.getvalue(),flush=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('mask.csv',summary.getvalue());z.writestr('weights.json',weights);z.writestr('counts.json',js(rows));z.writestr('s3_receipts.json',js(receipts));z.write(Path(__file__),'mask224.py')
rc=e.put('mask.zip',buf.getvalue())
atomic(out/'mask.zip',buf.getvalue());atomic(out/'mask_receipt.json',js(rc))
print('MASK_DONE',rc,flush=True)
