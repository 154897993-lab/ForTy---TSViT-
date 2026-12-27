"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_diag04';out.mkdir(exist_ok=True)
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
for name,buf in [('dev.json',plan),('weights.json',weights),('diag04.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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
protocol="""Post hoc diagnosis, not model selection. Same frozen predictions and masks as factor03b. Cloud pixel margin combinations D, A, C, 2D+A, 2D+C, 2D+A+C. For each paired cloud date and seed measure changes in TP and FP vs DualSup (D), confidence and class. Also suppress each season in the SAME clear four-season stack, compare on identical footprint to distinguish season removal from spatial sampling. Plus same-location paired clear reference for diagnosis only. Dev 224 separate. Diagnostics do not replace prospective evaluation."""
for name,buf in [('protocol.txt',protocol.encode()),('case.json',js({k0:sites[k0]})),('factor03b.py',(old03/'factor03b.py').read_bytes())]:
 atomic(out/name,buf);e.put(name,buf)
def density(c):
 z=np.pad(c.astype(np.int32),10,mode='constant')
 def box(z):
  s=np.pad(z,((1,0),(1,0))).cumsum(0).cumsum(1)
  return s[21:,21:]-s[:-21,21:]-s[21:,:-21]+s[:-21,:-21]
 return (box(z)/box(np.pad(np.ones_like(c,dtype=np.int32),10))).astype(np.float32)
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
def choose(x,i,c):
 assert c.any()
 blue=np.stack([x[h,0]*e.E.sd[h,0]+e.E.mu[h,0] for h in range(4)])
 middle=np.median(np.delete(blue,i,axis=0),axis=0)
 evidence=float(np.mean((blue[i,c]>.14)&(blue[i,c]-middle[c]>.06)))
 d=density(c)
 batch=np.repeat(x[None],4,axis=0)
 batch[1,i,:,c]=0;batch[2,i]=0
 batch[3]=batch[1];batch[3,i]*=(1-d)[None]
 raw,M,D,T=margins(batch)
 A=raw[::3]>=0
 h=np.where(c,D,M);v=np.where(c,D,T)
 hard=h[2::3]>=0
 combined=fuse(v)
 ok=evidence>=.15
 result=[A]
 for z in range(8):
  pred=v if z&2 else h
  pred=fuse(pred) if z&4 else pred[2::3]>=0
  result.append(A if z&1 and not ok else pred)
 return np.stack(result),evidence,(raw,M,D,T)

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
 drops=np.repeat(x[None],4,axis=0)
 for j in range(4):drops[j,j]=0
 counter=margins(drops)
 rec={'group':row['group'],'events':[]}
 for u,o in zip(sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])),prior['pairs'],strict=True):
  i=e.K.index(u['season']);c=np.isin(masks[u['cloud']],[8,9,10])
  assert o['cloud']==u['cloud'] and o['season']==i and o['clear']==u['clear']
  q=x.copy();q[i]=ims[u['cloud']]
  pred,ev,(raw,M,D,T)=choose(q,i,c)
  assert ev==o['evidence'] and np.array_equal(counts(pred,t),o['full']) and np.array_equal(counts(pred,t,c),o['inside'])
  assert np.array_equal(pred[[1,2,5,6]][:,:,c],pred[[3,4,7,8]][:,:,c])
  assert np.array_equal(D>=0,counter[i]>=0)
  z=arms(D)
  assert np.array_equal(z[0][:,c],pred[1][:,c]) and np.array_equal(z[-1][:,c],pred[5][:,c])
  v=dict(day=u['cloud'],paired=u['clear'],season=i,frac=float(c.mean()),evidence=ev,cloud=counts(z,t,c).tolist(),
         changes=flip(z,z[0],t,c),out_delta_S=flip(pred[8],pred[6],t,~c),
         full=counts(pred,t).tolist(),inside=counts(pred,t,c).tolist(),
         season_drop=[counts(arms(a)[[0,5]],t,c).tolist() for a in counter])
  if k==k0:
   q[i]=ims[u['clear']]
   ref=margins([q,x,q,x])
   v['ref']=counts(arms(ref[0]),t,c).tolist()
   v['masked']=counts(arms(M),t,c).tolist()
   v['base_clear']=counts(arms(ref[1]),t,c).tolist()
   lost=c&t&z[0]&~z[-1]
   v['n_lost']=int(lost.sum())
   v['oppose']=[int((lost&~z[1]&~z[2]).sum()),int((lost&~z[1]&z[2]).sum()),int((lost&z[1]&~z[2]).sum())]
   v['only_A_loss']=int((lost&~z[3]).sum())
   v['only_C_loss']=int((lost&~z[4]).sum())
   v['labels']={str(h):int((lost&(y==h)).sum()) for h in np.unique(y)}
   v['scl']={str(h):int((lost&(masks[u['cloud']]==h)).sum()) for h in (8,9,10)}
   v['restored']=int((lost&arms(ref[0])[-1]).sum())
   v['loss_dates']=np.sum(lost,axis=(1,2)).tolist()
   v['unique_lost']=int(lost.any(0).sum())
   v['all_lost']=int(lost.all(0).sum())
  rec['events'].append(v)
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
