"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_diag08';out.mkdir(exist_ok=True)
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
for name,buf in [('dev.json',plan),('weights.json',weights),('diag08.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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
protocol="""Exploratory, fixed case 0034392 on 2018-08-11 cloud footprint. Freeze 9 nets, no gradient, no tuning. In normalized input space scale all ten Aug 6 summer bands jointly from the training means (0) to clear (1). Midpoint directional derivatives by central differences h=0.005, independent 32/64-step estimates. Scores are signed decision margins tanh((maxForest-maxOther)/2), fusion (2D + A + C)/4. Report per-band contributions to restoring margin, not F1 points. Masks selected at missing summer: forest where DualSup correct but fusion missed, forest baseline all, and forest both correct. Each pixel and seed is one event. This is conditional on the interpolation path. Other seasons held constant; diagnostic clear data never fed into benchmark."""
for name,buf in [('protocol.txt',protocol.encode()),('case.json',js({k0:sites[k0]})),('factor03b.py',(old03/'factor03b.py').read_bytes())]:
 atomic(out/name,buf);e.put(name,buf)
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

import csv,zipfile
torch.set_num_threads(1)
r=sites[k0];ims,masks,y,_=fetch(k0)
x=np.stack([ims[r['clear'][ss]] for ss in e.K])
mask=(y>0)&np.isin(masks['2018-08-11'],[8,9,10])
missing=x.copy();missing[2]=0
def terms(z):
 a,c,d=[np.tanh(z[i::3]*.5) for i in range(3)]
 return np.stack([d,a,c,(a+c+2*d)*.25])
o,fin=[terms(t) for t in margins([missing,x,x,x])[:2]]
lost=(o[0]>=0)&(o[3]<0)&mask
assert lost.sum()==4460 and (lost&(fin[3]>=0)).sum()==4428
sel=np.stack([lost,np.broadcast_to(mask,lost.shape),mask&(o[0]>=0)&(o[3]>=0)])
labels=['lost','forest','both_correct']
bands='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
cases=['D','A','C','F']
q=torch.from_numpy(sel.reshape(3,-1).astype('float32')).cuda()
q=q/q.sum(1,keepdim=True)
@torch.inference_mode()
def calc(scale):
 ans=[]
 for k in range(0,len(scale),8):
  n=scale[k:k+8]
  batch=np.repeat(x[None],len(n),axis=0)
  batch[:,2]*=n[:,:,None,None]
  xb=torch.from_numpy(np.stack([e.E.pad(t.reshape(40,264,264)) for t in batch])).cuda()
  vals=[]
  for net in e.E.M.values():
   z=net(xb)[:,:,:264,:264]
   vals.append(torch.tanh(.5*(z[:,:2].amax(1)-z[:,2:].amax(1))))
  z=torch.stack(vals,1)
  a,c,d=z[:,0::3],z[:,1::3],z[:,2::3]
  scores=torch.stack([d,a,c,(a+c+2*d)*.25],1)
  ans.append((scores.flatten(2)@q.T).cpu().numpy().astype(float))
 return np.concatenate(ans)
base,full=calc(np.array([[0]*10,[1]*10],np.float32))
truth=full-base
for j,mat in enumerate([o,fin]):
 ref=np.array([[score[sl].mean(dtype=float) for sl in sel] for score in mat])
 assert np.max(abs([base,full][j]-ref))<.0001
print('exact',base[:,0],full[:,0],truth[:,0],flush=True)
sums={}
for steps in [32,64]:
 h=.005
 a=(np.arange(steps)+.5)/steps
 points=a[:,None,None]+np.concatenate([np.eye(10),-np.eye(10)])[None]*h
 z=calc(points.reshape(-1,10).astype(np.float32)).reshape(steps,20,4,3)
 v=(z[:,:10]-z[:,10:]).mean(0)/(2*h)
 assert np.isfinite(v).all()
 sums[steps]=v
 print(steps,'max error',np.abs(v.sum(0)-truth).max(),'lost fusion',v[:,3,0].round(4),'lost C',v[:,2,0].round(4),flush=True)
print('stability',abs(sums[64]-sums[32]).max(),flush=True)
f=io.StringIO();w=csv.writer(f);w.writerow(['region','events','model','steps','absent','present','change','residual',*bands])
for j,sl in enumerate(sel):
 for m,model in enumerate(cases):
  for n,u in sums.items():
   v=u[:,m,j]
   w.writerow([labels[j],sl.sum(),model,n,base[m,j],full[m,j],truth[m,j],truth[m,j]-v.sum(),*v])
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('path.csv',f.getvalue().encode())
 for name in ['diag08.py','case.json','protocol.txt','weights.json','eu_eval.py','six_eval.py']:z.write(out/name,name)
rr=e.put('path.zip',buf.getvalue());e.put('receipt.json',js(rr))
print('VERIFIED',rr,flush=True)
