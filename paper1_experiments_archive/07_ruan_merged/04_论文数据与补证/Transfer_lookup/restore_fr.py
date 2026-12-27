from pathlib import Path
import json,subprocess,hashlib,zipfile,concurrent.futures as cf,numpy as np
from flair_prepare_main import MODES,satellite,annotation,archive_index
p=json.load(open('fr_rebuild.json'));g=p['geom'];t=p['dates']
root=Path('/opt/dlami/nvme/p1_qual_v05');root.mkdir(exist_ok=True);(root/'six').mkdir(exist_ok=True)
def load(r):
 path=root/Path(r['archive']).name
 if not path.exists():
  dest=path.with_suffix('.part')
  assert r['download_url'].startswith('https://huggingface.co/datasets/IGNF/FLAIR-HUB/resolve/c2f8ae2ee1e24aed0280fa59875aab9b7c04125f/')
  subprocess.run(['curl','-fsSL','--retry','3','--max-time','420','-o',str(dest),r['download_url']],check=True)
  assert dest.stat().st_size==int(r['bytes'])
  with dest.open('rb') as file:assert hashlib.file_digest(file,'sha256').hexdigest()==r['sha256']
  dest.replace(path)
 print('VERIFIED',path.name,flush=True)
with cf.ThreadPoolExecutor(5) as pool:list(pool.map(load,p['index']))
for roi in g:
 d=roi.split('_')[0];cache={}
 for k in MODES:
  z=zipfile.ZipFile(root/f'{d}_{k}.zip')
  cache[k]=z,archive_index(z,k)
 def read(k,j):
  z,idx=cache[MODES[j]]
  return z.read(idx[k])
 keys=g[roi].keys() & t.keys()
 for j in MODES:keys=keys & cache[j][1].keys()
 assert keys
 _,_,h,w=map(int,g[roi][next(iter(keys))])
 dates={s:i for i,s in enumerate(sorted({s for k in keys for s in t[k].values()}))}
 y=np.full((10*h,10*w),-100,np.int8)
 x=np.zeros((len(dates),10,*y.shape),np.uint16)
 c=np.full((len(dates),*y.shape),255,np.uint8);sn=c.copy()
 for k in sorted(keys):
  a,b=map(int,g[roi][k][:2]);r=slice(10*a-10,10*a);q=slice(10*b-10,10*b)
  y[r,q]=annotation(read(k,0))
  v=satellite(read(k,2),10);u=satellite(read(k,1),2)
  assert len(v)==len(u)==len(t[k])
  ids=[dates[t[k][str(i+1)]] for i in range(len(v))]
  x[ids,:,r,q]=v;sn[ids,r,q]=u[:,0].clip(0,255);c[ids,r,q]=u[:,1].clip(0,255)
 np.savez(root/'six'/(roi+'.npz'),y=y,dates=list(dates),x=x,c=c,s=sn)
 print('REBUILT',roi,y.shape,flush=True)

