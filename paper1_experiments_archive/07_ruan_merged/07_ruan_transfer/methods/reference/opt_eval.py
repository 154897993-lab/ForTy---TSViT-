"""Frozen paired robustness sweep, independent transformations and temporal draws."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,torch
import night_plan as p, six_eval as e
from seven_report import report
phase=int(sys.argv[1]); check='--check' in sys.argv
root=Path('opt')/('%04d'%phase);out=root/'out';out.mkdir(parents=True,exist_ok=True)
mode=['flip','dihedral','context','median3','nearest','median5','cloud10','cloud20','age90','age180'][phase] if phase<10 else 'resample'
@torch.inference_mode()
def predict(batch):
 h,w=batch.shape[-2:]
 def transform(z,k):
  z=torch.rot90(z,k%4,(-2,-1))
  return z.flip(-1) if k>=4 else z
 def undo(z,k):return torch.rot90(z.flip(-1) if k>=4 else z,-(k%4),(-2,-1))
 shifts=[(0,0),(8,0),(0,8),(8,8)] if mode=='context' else [(0,0)]
 codes={'flip':[0,4],'dihedral':list(range(8))}.get(mode,[0])
 inputs=[]
 for a,b in shifts:
  z=np.pad(batch,((0,0),(0,0),(a,16-a+(-h)%16),(b,16-b+(-w)%16)),mode='reflect') if mode=='context' else np.stack([e.pad(x) for x in batch])
  src=torch.from_numpy(z).cuda()
  for k in codes:inputs.append((transform(src,k),k,a,b))
 preds=[]
 for net in e.M.values():
  total=None
  for t,k,a,b in inputs:
   logits=undo(net(t),k)[:,:,a:a+h,b:b+w]
   if total is None:total=logits.clone();first=logits.argmax(1)<2
   else:total.add_(logits)
  preds.append(torch.stack([first,total.argmax(1)<2]))
 return torch.stack(preds).cpu().numpy()
def run(r):
 dest=out/(r+'.csv')
 if dest.exists():return
 a=json.loads((p.plans/(r+'.json')).read_text())
 stats=e.new()
 if not a['obs']:return e.save(stats,dest)
 with np.load(p.src(r)) as f:y,x,c,s,d=[f[k] for k in ('y','x','c','s','dates')]
 valid=(x!=0).any(1)&(c<=100)&(s<20)
 mask=valid&(y>=0)
 day=np.array([e.datetime.strptime(t,'%Y%m%d').toordinal() for t in d])
 season=np.array([e.B.season(t) for t in d])
 base=np.zeros((4,10,*y.shape),np.float32)
 for k,i in enumerate(a['base']):
  if i!=None:base[k]=e.norm(x[i],k)*(valid[i]&(c[i]==0))
 def altered(i,k):
  aux=base.copy()
  for l in range(4):
   if l==k:continue
   dist=abs(day-day[i]);idx=np.flatnonzero((season==l)&(dist<=dict(age90=90,age180=180).get(mode,365)))
   if not len(idx):aux[l]=0;continue
   idx=idx[np.argsort(dist[idx],kind='stable')]
   good=valid[idx]&(c[idx]<=dict(cloud10=10,cloud20=20).get(mode,0))
   if mode=='resample':
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{r}_{i}_{l}_{phase}'.encode()).digest()[:8],'little'))
    order=rng.permutation(len(idx));idx=idx[order];good=good[order]
   n=dict(median3=3,median5=5).get(mode,1)
   stack=np.full((n,10,*y.shape),np.nan,np.float32)
   rank=np.zeros_like(y,dtype=int)
   for j,g in zip(idx,good):
    rows,cols=np.where(g&(rank<n))
    stack[rank[rows,cols],:,rows,cols]=x[j,:,rows,cols];rank+=g
   import warnings
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    val=np.nanmedian(stack,axis=0)
   aux[l]=e.norm(np.nan_to_num(val),l)*(rank>0)
  return aux
 for start in range(0,len(a['obs']),4):
  rows=a['obs'][start:start+4];batch=[]
  for i,date,k,b,frac,j,old in rows:
   z=base.copy();z[k]=e.norm(x[i],k)*(x[i]!=0).any(0)
   batch.append(z)
   if phase>=3:
    aux=altered(i,k);aux[k]=z[k];batch.append(aux)
  pred=predict(np.stack(batch).reshape(-1,40,*y.shape))
  for j,(i,date,k,b,frac,ref,old) in enumerate(rows):
   pair=[pred[:,0,j],pred[:,1,j]] if phase<3 else [pred[:,0,j*2],pred[:,0,j*2+1]]
   for name,z in zip(['control',mode],pair):
    for sub,v in [('all',mask[i]),('strict',mask[i]&(c[i]==0)),('cloud',mask[i]&(c[i]>=60))]:
     e.counts(stats,('sunny' if b==0 else 'cloudy',name,sub),z,y,v)
 e.save(stats,dest)
rs=p.test+sorted(p.extra)
print('PHASE',phase,mode,len(rs))
for i,r in enumerate(rs[:1] if check else rs):
 if Path('PAUSE_SEVEN').exists():sys.exit(2)
 run(r)
 if i%10==0:print(time.strftime('%T'),mode,i+1,flush=True)
report(root,check,True)
