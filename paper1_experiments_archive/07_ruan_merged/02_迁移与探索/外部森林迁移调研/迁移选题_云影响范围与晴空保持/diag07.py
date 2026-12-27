"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_diag07';out.mkdir(exist_ok=True)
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
for name,buf in [('dev.json',plan),('weights.json',weights),('diag07.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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
protocol="""Summer sensitivity. Original weights, no training. Paired evaluation over same cloud footprints on clear stack. Three alternatives to training mean: (local) replace a band with its same-tile summer mean, (time) replace with same-location spring-autumn mean in reflectance, (half) halve normalized summer band towards training mean. Reproduce whole summer and full controls, count flips in all 3 seeds. No tuning, exploratory stress tests only. Primary subset real summer dates, one external case separate. Per-observation recovered array counts forest misses after fusion vs Dual when dropping summer, also missed under perturbation, also missed on intact stack."""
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
def arms(x):
 u=np.tanh(x*.5);a,c,d=u[0::3],u[1::3],u[2::3]
 return np.stack([d,a,c,a+2*d,c+2*d,a+c+2*d])>=0

bands='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
groups={**{h:[j] for j,h in enumerate(bands)},'RGB':[0,1,2],'rededge':[3,4,5],'NIR':[6,7],'SWIR':[8,9]}
modes={'clear':('clear',[]),'no_summer':('zero',list(range(10)))}
groups['all']=list(range(10))
for mode in ['local','time','half']:
 for name,idx in groups.items():modes[mode+'_'+name]=mode,idx
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];t=y>0
 prev=root/'idea224_diag04'
 blob=(prev/(k+'.json')).read_bytes()
 assert e.sha(blob)==json.loads((prev/(k+'.receipt')).read_bytes())[2]
 prior=json.loads(blob)
 x=np.stack([ims[row['clear'][q]] for q in e.K])
 lab=[np.isin(masks[r['day']],[8,9,10]) for r in prior['events']]
 mu=e.E.mu[:,:,None,None];sd=e.E.sd[:,:,None,None]
 refl=x*sd+mu
 interp=((refl[1]+refl[3])*.5-mu[2])/sd[2]
 opt={'clear':x[2],'zero':np.zeros_like(x[2]),'half':x[2]*.5,'time':interp,'local':np.broadcast_to(x[2].mean((1,2),keepdims=True),x[2].shape)}
 assert np.isfinite(interp).all() and np.allclose(interp*sd[2]+mu[2],(refl[1]+refl[3])*.5,atol=1e-6)
 allz=[]
 for j in range(0,len(modes),4):
  batch=np.repeat(x[None],4,0)
  for h,(mn,indices) in enumerate(list(modes.values())[j:j+4]):batch[h,2,indices]=opt[mn][indices]
  for z in margins(batch)[:len(modes)-j]:allz.append(arms(z))
 allz=np.array(allz)
 baseline=json.loads((root/'idea224_diag06'/(k+'.json')).read_bytes())
 rec={'group':row['group'],'events':[]}
 for c,o in zip(lab,prior['events'],strict=True):
  data=counts(allz,t,c)
  assert np.array_equal(data[1,[0,5]],o['season_drop'][2])
  ref=baseline['events'][len(rec['events'])]
  assert ref['day']==o['day'] and np.array_equal(data[:2],ref['count'][:2])
  lost=c&t&allz[1,0]&~allz[1,5]
  miss=(~allz[:,5]&lost).sum((1,2,3))
  rec['events'].append(dict(day=o['day'],count=data.tolist(),lost=int(lost.sum()),still_missed=miss.tolist()))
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

import zipfile,csv
with io.BytesIO() as buf:
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
  for name in ['diag07.py','dev_ready.json','case_ready.json','protocol.txt','weights.json','factor03b.py','eu_eval.py','six_eval.py']:z.write(out/name,name)
  dataset={}
  def read(k):
   r=json.loads((out/(k+'.receipt')).read_bytes())
   data=e.s3.get_object(Bucket=e.B,Key=r[0])['Body'].read()
   assert e.sha(data)==r[2] and len(data)==r[1]
   return k,json.loads(data)
  with cf.ThreadPoolExecutor(10) as pool:dataset=dict(pool.map(read,sites))
  z.writestr('counts.json',js(dataset))
  f=io.StringIO()
  wr=csv.writer(f);wr.writerow(['scope','input','D','A','C','2D+A','2D+C','2D+A+C'])
  for lab,obs in [('dev',[v for k in sorted(dev) for v in dataset[k]['events']]),('summer',[v for k in sorted(dev) for v in dataset[k]['events'] if 6<=int(v['day'][5:7])<=8])]+[(v['day'],[v]) for v in dataset[k0]['events']]:
   tp,fp,fn,n=np.moveaxis(np.sum([v['count'] for v in obs],axis=0),-1,0)
   scores=(200*tp/(2*tp+fp+fn)).mean(-1)
   for name,score in zip(modes,scores):
    wr.writerow([lab,name,*score])
    if name in ['clear','no_summer','drop_NIR','drop_SWIR','drop_RGB','drop_rededge','keep_NIR','keep_SWIR','keep_RGB','keep_rededge']:print(lab,name,score.round(3),flush=True)
  z.writestr('scores.csv',f.getvalue().encode())
 assert zipfile.ZipFile(buf).testzip() is None
 rr=e.put('summer_diagnostic.zip',buf.getvalue())
 e.put('summer_receipt.json',js(rr))
 print('VERIFIED',rr,flush=True)
