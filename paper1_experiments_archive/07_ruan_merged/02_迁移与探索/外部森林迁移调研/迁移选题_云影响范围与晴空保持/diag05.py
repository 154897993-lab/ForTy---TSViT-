"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_diag05';out.mkdir(exist_ok=True)
lock=open(out/'gpu.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=root/'idea224_mask'
sites=json.loads((old/'plan.json').read_bytes())
ps=json.load(open('strict_main_final/plan.json'))
order=list(json.load(open('zero_v1/weights.json')))
import eu_eval as e
torch=e.E.torch
torch.set_num_threads(1)
e.out=out
assert e.sha((old/'plan.json').read_bytes())=='fbb18f789ee585941a033f7ba33dff249590720db9a9ae956ab0ad7a2302aaf8'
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
for name,buf in [('dev.json',plan),('weights.json',weights),('diag05.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
 if (out/name).exists():assert (out/name).read_bytes()==buf
 atomic(out/name,buf);e.put(name,buf)
print('FROZEN',e.sha(plan),torch.cuda.get_device_name(),flush=True)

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



old03=root/'idea224_factor03b'
assert e.sha((old03/'factor03b.py').read_bytes())=='3be0218056d32e38a74a1225d974aa09620f0e6591867ae2b1ffd40047f16a30'
assert (old03/'weights.json').read_bytes()==weights
dev=set(sites)
extra=json.loads((old03/'new.json').read_bytes())['rows']
k0='0034392'
assert k0 not in dev
sites[k0]=extra[k0]
for d,(_,_,url) in sites[k0]['inputs'].items():
 h=json.loads((root/'strict_main_with_gcs'/(k0+'.json')).read_bytes())['offsets'][d]
 assert offs.setdefault(url,h)==h
protocol="""Attribution outside the cloud only. With frozen models, mask, same D inside and fixed gate, change only the radius of local cloud attenuation (0,3,10,20 pixels). 0 means mask-only, 10 is original. Count forest TP losses, gains and FP changes by distance band outside. Only diagnostic, no selection. Pixel-seed counts not independent observations."""
for name,buf in [('protocol.txt',protocol.encode()),('case.json',js({k0:sites[k0]})),('factor03b.py',(old03/'factor03b.py').read_bytes())]:
 atomic(out/name,buf);e.put(name,buf)
def density(c,r):
 z=np.pad(c.astype(np.int32),r,mode='constant')
 L=2*r+1
 def box(z):
  s=np.pad(z,((1,0),(1,0))).cumsum(0).cumsum(1)
  return s[L:,L:]-s[:-L,L:]-s[L:,:-L]+s[:-L,:-L]
 return (box(z)/box(np.pad(np.ones_like(c,dtype=np.int32),r))).astype(np.float32)
@torch.inference_mode()
def margins(batch):
 x=torch.from_numpy(np.stack([e.E.pad(x.reshape(40,264,264)) for x in batch])).cuda()
 vals=[]
 for net in e.E.M.values():
  z=net(x)[:,:,:264,:264]
  vals.append(z[:,:2].amax(1)-z[:,2:].amax(1))
 score=torch.stack(vals,1).cpu().numpy()
 assert np.isfinite(score).all()
 return score
def counts(z,t,mask=None):
 if mask is not None:z=z[...,mask];t=t[mask]
 else:z=z.reshape(*z.shape[:-2],-1);t=t.ravel()
 tp=(z&t).sum(-1)
 return np.stack([tp,z.sum(-1)-tp,t.sum()-tp,np.full_like(tp,t.size)],-1)

def fuse(x):
 m=np.tanh(x*.5)
 return (m[0::3]+m[1::3]+2*m[2::3])>=0
def arms(x):
 u=np.tanh(x*.5);a,c,d=u[0::3],u[1::3],u[2::3]
 return np.stack([d,a,c,a+2*d,c+2*d,a+c+2*d])>=0
def flip(alt,base,t,c):
 lose=base&~alt&c
 gain=alt&~base&c
 return np.stack([(lose&t).sum((-2,-1)),(gain&t).sum((-2,-1)),(lose&~t).sum((-2,-1)),(gain&~t).sum((-2,-1))],-1).tolist()
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];t=y>0
 prior=(old03/(k+'.json')).read_bytes()
 assert e.sha(prior)==json.loads((old03/(k+'.receipt')).read_bytes())[2]
 prior=json.loads(prior)
 x=np.stack([ims[row['clear'][q]] for q in e.K])
 rec={'group':row['group'],'events':[]}
 for u,o in zip(sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])),prior['pairs'],strict=True):
  i=e.K.index(u['season']);c=np.isin(masks[u['cloud']],[8,9,10])
  assert o['cloud']==u['cloud'] and o['season']==i
  if o['evidence']<.15:continue
  q=x.copy();q[i]=ims[u['cloud']]
  q[i,:,c]=0
  batch=np.repeat(q[None],4,axis=0)
  densities=[density(c,r) for r in [3,10,20]]
  for j,dc in enumerate(densities,1):batch[j,i]*=(1-dc)[None]
  raw=margins(batch)
  pred=np.stack([fuse(z) for z in raw])
  outside=counts(pred,t,~c)
  assert np.array_equal(outside[[0,2]],(np.array(o['full'])-np.array(o['inside']))[[6,8]])
  distance=1+sum((dc==0).astype(np.int32) for dc in densities)
  strata=[flip(pred,pred[0],t,(distance==j)&~c) for j in range(1,5)]
  rec['events'].append(dict(day=u['cloud'],season=i,inside=o['inside'][8],outside=outside.tolist(),bands=strata))
 return js(rec)
def save(k,buf):
 for a in range(3):
  try:
   rr=e.put('counts/'+k+'.json',buf)
   assert e.sha(e.s3.get_object(Bucket=e.B,Key=rr[0])['Body'].read())==rr[2]
   atomic(out/(k+'.json'),buf);atomic(out/(k+'.receipt'),js(rr))
   print('GUARD',k,len(sites[k]['rows']),time.strftime('%H:%M:%S'),flush=True)
   return
  except Exception:
   if a==2:raise
   time.sleep(2)
def batch(keys):
 todo=[k for k in keys if not (out/(k+'.receipt')).exists()]
 
 with cf.ThreadPoolExecutor(3) as reader,cf.ThreadPoolExecutor(2) as writer:
  jobs={};writes=[]
  for j,k in enumerate(todo):
   for s in todo[j:j+4]:
    if s not in jobs:jobs[s]=reader.submit(fetch,s)
   if len(writes)>=3:writes.pop(0).result()
   writes.append(writer.submit(save,k,run(k,jobs.pop(k).result())))
  for w in writes:w.result()
def finish(cohort,keys):
 assert len(keys)==len(set(keys))>0
 obj={'rows':{k:sites[k] for k in keys},'receipts':{k:json.loads((out/(k+'.receipt')).read_bytes()) for k in keys},'weights':e.sha(weights),'protocol':e.sha(protocol.encode())}
 b=js(obj)
 name=cohort+'.json'
 if not (out/name).exists() or (out/name).read_bytes()!=b:
  print('READY',cohort,len(keys),e.put(name,b),flush=True)
  atomic(out/name,b)

batch([k0])
finish('case_ready',[k0])
batch(sorted(dev))
finish('dev_ready',sorted(dev))
print('DONE',flush=True)
