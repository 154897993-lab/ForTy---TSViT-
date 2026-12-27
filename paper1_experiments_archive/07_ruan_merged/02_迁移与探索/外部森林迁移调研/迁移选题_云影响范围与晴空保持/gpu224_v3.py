"""Frozen weights, paired external data only. Run from ~/eu18."""
import os, time, json, io, fcntl, traceback, shutil, collections, concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18'
os.chdir(root)
out=root/'idea224_v3'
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
for name,buf in [('plan.json',plan),('weights.json',weights),('gpu224_v3.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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
@torch.inference_mode()
def forward(batch,onlyA=False):
 x=torch.from_numpy(np.stack([e.E.pad(a) for a in batch])).cuda()
 m=[];p=[]
 for name,model in e.E.M.items():
  if onlyA and not name.startswith('A'):continue
  y=model(x)[:,:,:264,:264]
  m.append(y[:,:2].amax(1)-y[:,2:].amax(1))
  if not onlyA:p.append(y.softmax(1)[:,:2].sum(1))
 ma=torch.stack(m,1).cpu().numpy()
 assert np.isfinite(ma).all()
 return ma,None if onlyA else torch.stack(p,1).cpu().numpy()
def run(k,stuff):
 ims,masks,y,offset=stuff
 assert set(np.unique(y)).issubset({0,1,2})
 row=sites[k];base=tuple(row['clear'][s] for s in e.K)
 tests=[];multi={}
 for u in sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])):
  i=e.K.index(u['season']);a=list(base);a[i]=u['clear'];b=a.copy();b[i]=u['cloud']
  tests.append((tuple(a),tuple(b),i));multi.setdefault(i,u['cloud'])
 combos=[]
 for code in range(1,16):
  idx=[j for j in range(4) if code>>j&1]
  if all(i in multi for i in idx):combos.append(tuple(multi.get(i) if i in idx else base[i] for i in range(4)))
 keys=list(dict.fromkeys([base]+[q for a,b,i in tests for q in (a,b)]+combos))
 def stack(q):return np.concatenate([ims[d] for d in q])
 pred={};prob={}
 for j in range(0,len(keys),4):
  chunk=keys[j:j+4];inputs=[stack(q) for q in chunk]
  ma,pr=forward(inputs)
  original=e.E.predict(np.stack([e.E.pad(a) for a in inputs]))[:,:,:264,:264]
  assert np.array_equal(original.swapaxes(0,1),ma>=0),('original pixel mismatch',k,j)
  for q,z,p in zip(chunk,ma,pr):pred[q]=z;prob[q]=p
 counts=collections.defaultdict(lambda:np.zeros((9,4),np.int64))
 def check(name,q,v):
  z=pred[q][:,v]>=0;t=y[v]>0;tp=(z&t).sum(1)
  counts[name]+=np.stack([tp,z.sum(1)-tp,t.sum()-tp,np.full(9,t.size)],1)
 one=np.ones(y.shape,bool)
 check('clear',base,one)
 outdata=dict(y=y,clear=pred[base],clearprob=prob[base],dates=np.asarray(tests[0][0]),n=len(tests))
 for j,(a,b,i) in enumerate(tests):
  s=masks[b[i]];c=np.isin(s,[8,9,10]);assert .1<=c.mean()<=.75
  check('cloudy',b,one);check('covered',b,c);check('reference',a,c)
  rng=np.random.default_rng(int(k)*10000+j)
  shifted=np.roll(c,rng.integers(55,210,size=2),axis=(0,1))
  def replace(q,v,fill=0):
   x=stack(q);x[10*i:10*(i+1),v]=fill;return x
  valid=np.isin(s,[4,5,6])
  # Local alternative: 32x32 tile median, falling back to scene clear median or training mean.
  src=ims[b[i]];med=np.empty_like(src)
  default=np.median(src[:,valid],axis=1) if valid.any() else np.zeros(10)
  for r in range(0,264,32):
   for t in range(0,264,32):
    w=np.s_[r:r+32,t:t+32];u=valid[w]
    value=np.median(src[:,w[0],w[1]][:,u],axis=1) if u.any() else default
    med[:,w[0],w[1]]=value[:,None,None]
  variants,_=forward([replace(b,c),replace(b,shifted),replace(b,c,med[:,c]),replace(a,c)],True)
  for label,data in dict(scl=s,raw=pred[b],prob=prob[b],ref=pred[a],alt=variants,days=[a[i],b[i]],season=i).items():outdata[label+str(j)]=data
 for name,v in counts.items():
  delta=v-ref[k][name]
  assert (delta[:,3]==0).all() and (delta[:,0]+delta[:,2]==0).all()
  assert abs(delta).max() <= max(50,0.002*v[0,3]), (k,name,delta)
  outdata['diff_'+name]=delta
  outdata['cm_'+name]=v
 buf=io.BytesIO();np.savez(buf,**outdata)
 return buf.getvalue()
def save(k,buf):
 for attempt in range(3):
  try:
   receipt=e.put('scores/'+k+'.npz',buf)
   atomic(out/(k+'.receipt'),js(receipt))
   print('SAVED',k,len(sites[k]['rows']),len(buf),time.strftime('%H:%M:%S'),flush=True)
   return
  except Exception:
   if attempt==2:raise
   time.sleep(2)
pending=[k for k in sorted(sites,key=lambda k:(len(sites[k]['rows']),k)) if not (out/(k+'.receipt')).exists()]
errors=[]
with cf.ThreadPoolExecutor(3) as reader,cf.ThreadPoolExecutor(2) as writer:
 jobs={};writes=[]
 for j,k in enumerate(pending):
  for s in pending[j:j+4]:
   if s not in jobs:jobs[s]=reader.submit(fetch,s)
  try:
   if len(writes)>=3:writes.pop(0).result()
   buf=run(k,jobs.pop(k).result())
   writes.append(writer.submit(save,k,buf))
  except Exception:
   traceback.print_exc();errors.append(k)
   if len(errors)>=3:raise
 for w in writes:w.result()
assert not errors,errors
receipts={k:json.loads((out/(k+'.receipt')).read_bytes()) for k in sites}
r=e.put('gpu_receipts.json',js(receipts));atomic(out/'gpu_done.json',js(r))
print('GPU_DONE',len(receipts),r,flush=True)
