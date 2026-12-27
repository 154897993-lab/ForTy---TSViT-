import csv,json,sys,gzip,hashlib,zipfile,traceback
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
import night_plan as p
import six_eval as e
import cloud_haze_v2 as cloud
from flair_prepare_main import archive_index
from PIL import Image
import io
S=Path('seven');O=S/'out';D=S/'cloud'
assert e.B.digest('cloud_haze_v2.py')=='19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da'
@torch.inference_mode()
def forward(batch):
 h,w=batch[0].shape[-2:]
 z=torch.from_numpy(np.stack([e.pad(b.reshape(40,h,w)) for b in batch])).cuda()
 result=[]
 for net in e.M.values():
  logits=net(z)[:,:,:h,:w]
  pred=logits.argmax(1)<2
  prob=logits.softmax(1)[:,:2].sum(1)
  result.append(torch.stack([pred,torch.where(pred,prob,1-prob)],1))
 a=torch.stack(result).cpu().numpy()
 return [(a[:,j,0]>0,a[:,j,1]) for j in range(len(batch))]
def confidence(out,key,z,y,mask):
 if not mask.any():return
 pred,prob=z
 error=(pred[:,mask]!=y[mask]);hi=prob[:,mask]>=.9
 out[('confidence',*key)]+=np.stack([error.sum(1),hi.sum(1),(error&hi).sum(1),np.full(9,mask.sum())],1)
def cloudsen(name):
 path=O/('C_'+Path(name).stem+'.csv')
 if path.exists():return
 i=int(Path(name).stem.split('_')[-1]);row=meta[i]
 assert Path(name).stem.rsplit('_',1)[0]==row['roi_id'] and row['s2_date'].startswith('2020')
 def layer(k,typ='<i2'):return np.memmap(D/(k+'.dat'),mode='r',dtype=typ,shape=(975,512,512))[i,:509,:509]
 label=layer('EXTRA_lc10');mask=layer('LABEL_manual_hq','i1')
 x=np.stack([layer('L2A_'+b) for b in 'B2 B3 B4 B5 B6 B7 B8 B8A B11 B12'.split()])
 valid=np.isin(label,[10,20,30,40,50,60,70,80,90,100])&np.isin(mask,[0,1,2,3])&(x!=0).any(0)
 y=label==10;k=int(row['s2_date'][5:7])%12//3
 a=np.zeros((4,10,*y.shape),np.float32);a[k]=e.norm(x,k)*(x!=0).any(0)
 z=forward([a])[0];out=e.new()
 for sub,m in [('all',valid),('clear',mask==0),('thick',mask==1),('thin',mask==2),('shadow',mask==3),('cloud',np.isin(mask,[1,2]))]:
  e.counts(out,('cloudsen','single',sub),z[0],y,valid&m)
  confidence(out,('cloudsen',sub),z,y,valid&m)
 e.save(out,path)
geo={}
cache={}
def types(r,y):
 if not geo:
  for name in ['six','night']:geo.update(json.load(gzip.open(name+'_meta.gz','rt'))[0])
 d=r.split('_')[0]
 if d not in cache:
  cache.clear()
  z=zipfile.ZipFile(p.src(r).parent/(d+'_AERIAL_LABEL-COSIA.zip'))
  cache[d]=z,archive_index(z,'AERIAL_LABEL-COSIA')
 z,index=cache[d]
 a=np.zeros_like(y)
 starts=np.rint(np.linspace(0,512,11)).astype(int)[:-1]
 def reduce(b):return np.add.reduceat(np.add.reduceat(b.astype(np.int32),starts,0),starts,1)
 for key,(i,j,_,_) in geo[r].items():
  if key not in index:continue
  i=int(i)*10;j=int(j)*10
  with Image.open(io.BytesIO(z.read(index[key]))) as im:t=np.asarray(im)
  total=reduce(np.ones_like(t))
  a[i-10:i,j-10:j]=np.where(reduce(t==12)>=.75*total,12,np.where(reduce(t==13)>=.75*total,13,0))
 return a
def run(r):
 path=O/(r+'.csv')
 if path.exists():return
 a=json.loads((p.plans/(r+'.json')).read_text())
 out=e.new()
 with np.load(p.src(r)) as f:y,x,c,s,d=[f[k] for k in ('y','x','c','s','dates')]
 v=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
 clean=v&(c==0)
 h,w=y.shape
 base=np.zeros((4,10,h,w),np.float32)
 for k,i in enumerate(a['base']):
  if i!=None:base[k]=e.norm(x[i],k)*((c[i]==0)&(s[i]<20)&(x[i]!=0).any(0))
 chosen={}
 for i,date,k,b,f,j,_ in a['obs']:
  if b and j!=None:chosen.setdefault(b,(i,k,j,f))
 ty=types(r,y) if chosen else None
 for b,(i,k,j,f) in chosen.items():
  common=clean[j]&v[i];oc=common&(c[i]>=60)
  if not oc.any():continue
  aux=base.copy();aux[k]=0
  def insert(raw):
   q=aux.copy();q[k]=e.norm(raw,k)*(raw!=0).any(0);return q
  real=insert(x[i]);ref=insert(x[j])
  single=real*0;single[k]=real[k]
  field=cloud.generate_fractal_canvas(cloud.derived_seed(r,str(d[i]),13),max(256,h,w))[:h,:w]
  soft=cloud.field_to_soft_mask(field,float(oc.sum()/common.sum()))
  raw=np.broadcast_to(np.clip(x[j].transpose(1,2,0).astype(np.float32)/10000,0,1),(4,h,w,10))
  def sim(mask):
   z=cloud.mix_reflectance(raw,np.broadcast_to(mask,(4,h,w)),obs_mask=(raw!=0).any(-1,keepdims=True))
   return insert(z[k].transpose(2,0,1)*10000)
  fixed=sim((c[i]>=60).astype(np.float32))
  fractal=sim(soft)
  pred=forward([ref,real,aux,fixed,fractal,single])
  for name,z in zip(['clear','real','missing','shape_matched','fractal','single'],pred):
   for sub,mask in [('common',common),('occluded',oc),('intersection',oc&(soft>=.5))]:
    e.counts(out,('pair',name,sub),z[0],y,mask)
   if name in ['clear','real']:
    confidence(out,(name,'cloud_location'),z,y,oc)
    confidence(out,(name,'clear_location'),z,y,common&(c[i]==0))
    for code in [12,13]:
     e.counts(out,('type',name,str(code)),z[0],y,oc&((y==0)|((y==1)&(ty==code))))
 if all(a['multi']):
  ids=[q[0] for q in a['multi']];sun=[q[1] for q in a['multi']]
  m=clean[sun].all(0)&v[ids].all(0)
  if m.any():
   l=np.stack([e.norm(x[i],k)*(x[i]!=0).any(0) for k,i in enumerate(sun)])
   u=np.stack([e.norm(x[i],k)*(x[i]!=0).any(0) for k,i in enumerate(ids)])
   codes=[i for i in range(16) if i.bit_count()>=2]
   for start in range(0,len(codes),6):
    flags=[(np.arange(4)*0+i>>np.arange(4)).astype(int)%2==1 for i in codes[start:start+6]]
    batch=[np.where(f[:,None,None,None],u,l) for f in flags]
    pred=forward(batch+[l])
    for f,z in zip(flags,pred):
     hits=(c[ids][f]>=60).sum(0);n=f.sum()
     union=m&(hits>0);repeat=m&(hits>=2)
     if not union.any():continue
     ratio=repeat.sum()/union.sum();cover=union.sum()/m.sum()
     key='k%d_cov%d_overlap%d'%(n,np.searchsorted([.2,.4,.6,.8],cover,side='right'),np.searchsorted([.25,.5,.75],ratio,side='right'))
     for name,q in [('clear',pred[-1]),('real',z)]:
      e.counts(out,('overlap',key,name),q[0],y,union)
      for num in range(1,n+1):e.counts(out,('hits',f'{n}_{num}',name),q[0],y,m&(hits==num))
 e.save(out,path)
if __name__=='__main__':
 check='--check' in sys.argv
 jobs=[]
 if '--cloud' in sys.argv or check:
  meta=list(csv.DictReader(open(D/'metadata.csv')))
  assert len(meta)==975
  files=json.load(open(D/'manifest.json'))
  jobs.extend((cloudsen,f) for f in (files[:1] if check else files))
 if '--flair' in sys.argv or check:
  rs=p.test+sorted(p.extra)
  jobs.extend((run,r) for r in (rs[:1] if check else rs))
 errors=[]
 for i,(fn,r) in enumerate(jobs):
  try:fn(r)
  except Exception:traceback.print_exc();errors.append(r)
  if i%10==0:print('SEVEN',i+1,len(jobs),'errors',len(errors),flush=True)
 assert jobs and not errors,errors
 print('DONE',len(jobs))
