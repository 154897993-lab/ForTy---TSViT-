import json,gzip,zipfile,sys
from pathlib import Path
from flair_prepare_main import *
root=Path('night')
m,t=json.load(gzip.open('night_meta.gz','rt'))
def reconstruct(roi):
 d=roi.split('_')[0]
 if d not in cache:
  cache.clear()
  for kind in MODES:
   z=ZipFile(root/f'{d}_{kind}.zip')
   cache[kind]=z,archive_index(z,kind)
  cache[d]=1
 def read(k,j):
  z,idx=cache[MODES[j]]
  return z.read(idx[k])
 keys=m[roi].keys() & t.keys()
 for j in MODES:keys=keys & cache[j][1].keys()
 if not keys:return
 _,_,h,w=map(int,m[roi][next(iter(keys))])
 dates={s:i for i,s in enumerate(sorted({s for k in keys for s in t[k].values()}))}
 y=np.full((10*h,10*w),-100,np.int8)
 x=np.zeros((len(dates),10,*y.shape),np.uint16)
 c=np.full((len(dates),*y.shape),255,np.uint8);sn=c.copy()
 for k in sorted(keys):
  a,b=map(int,m[roi][k][:2]);r=slice(10*a-10,10*a);q=slice(10*b-10,10*b)
  y[r,q]=annotation(read(k,0))
  v=satellite(read(k,2),10);u=satellite(read(k,1),2)
  assert len(v)==len(u)==len(t[k])
  ids=[dates[t[k][str(i+1)]] for i in range(len(v))]
  x[ids,:,r,q]=v;sn[ids,r,q]=u[:,0].clip(0,255);c[ids,r,q]=u[:,1].clip(0,255)
 return y,dates,x,c,sn
cache={}
if __name__=='__main__':
 for i,roi in enumerate(sorted(m)):
  dest=root/(roi+'.npz')
  if dest.exists():continue
  v=reconstruct(roi)
  if v is None:continue
  y,dates,x,c,s=v
  if i%20==0:print(i,roi,x.shape,flush=True)
  tmp=dest.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez(f,y=y,dates=list(dates),x=x,c=c,s=s)
  tmp.replace(dest)
 print('REBUILT',len(list(root.glob('D*.npz'))))
