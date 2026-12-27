"""Read-only transfer archive figure builder. Run on the authorised project host.
Default mode reads archived US development cases only. No credentials in this file.
--replay explicitly enables inference, never training. No bucket writes.
"""
from pathlib import Path
from datetime import date
import csv,io,hashlib,json,gzip,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
P=Path(__file__).resolve().parent
assert __debug__
def read(n): return json.loads((P/n).read_text('utf-8-sig'))
H=lambda x: hashlib.sha256(x).hexdigest()
I=read('us_verified_index.json')
W=read('weights.json')
season=['winter','spring','summer','fall']
names=['A13','DualSup13','CACstar13']
audit=[]
def get(k,h,n=None):
 r=s3.get_object(Bucket='paper1-forty-20261125-7a4c',Key=k)
 b=r['Body'].read()
 assert (n is None or len(b)==n) and H(b)==h,k
 audit.append([k,h,len(b),r['ResponseMetadata']['RequestId']])
 return b
def readobj(name):
 k,n,h,*_=I[name]
 return get(k,h,n)
def rgb(array):
 return np.sqrt(np.clip(array[[2,1,0]].astype(float)/9500,0,1)).transpose(1,2,0)
def count(z,y,v):
 return [int((m&v).sum()) for m in (z&y,z&~y,~z&y,np.ones_like(v))]
def savepanel(rows,header,note,filename,labels):
 assert len(rows)>0
 fig,axes=plt.subplots(len(rows),len(labels),figsize=(7.09,7.09*len(rows)/len(labels)+1.1),squeeze=False)
 fig.subplots_adjust(left=.015,right=.985,top=1-.5/fig.get_figheight(),bottom=.47/fig.get_figheight(),hspace=.35,wspace=.06)
 for i,(desc,images) in enumerate(rows):
  assert len(labels)==len(images)
  for j,(ax,m) in enumerate(zip(axes[i],images)):
   if m.ndim==3:ax.imshow(m,interpolation='nearest')
   else:ax.imshow(m,interpolation='nearest',vmin=0,vmax=2,cmap=ListedColormap(['#f2f4f5','#694e9d' if labels[j]=='Cloud flag' else '#00735e','#afb7bf']))
   ax.set_axis_off()
   if not i:ax.set_title(labels[j],fontsize=8,weight='bold',color='#173547',pad=4)
  axes[i,0].text(0,-.05,desc,transform=axes[i,0].transAxes,fontsize=7,va='top',color='#263e4c')
 fig.text(.015,.985,header,weight='bold',fontsize=9,va='top',color='#173547')
 fig.text(.015,.012,note,fontsize=7,va='bottom',color='#334e60')
 for ext in ('pdf','png'):fig.savefig(out/(filename+'.'+ext),dpi=400,bbox_inches='tight')
 plt.close(fig)
def make_infer(root):
 import torch
 assert H((P/'forty_zero_forest_unet.py').read_bytes())==I['reference/forty_zero_forest_unet.py'][2]
 from forty_zero_forest_unet import ForestUNet
 assert H((P/'norm_stats.json').read_bytes())==I['reference/norm_stats.json'][2]
 norm=read('norm_stats.json')
 mu,sd=[np.asarray(norm[k],np.float32)[:,:,None,None] for k in ('mean','std')]
 nets=[]
 for name in names:
  fn,h,seed,nh=W[name];b=(root/fn).read_bytes();assert H(b)==h
  ck=torch.load(io.BytesIO(b),weights_only=True,map_location='cpu')
  assert int(ck['seed'])==seed and ck['provenance']['norm_stats_sha256']==nh==I['reference/norm_stats.json'][2]
  net=ForestUNet(**ck['model_config']);net.load_state_dict(ck['state_dict'],strict=True)
  nets.append(net.eval().requires_grad_(False).cuda())
 @torch.inference_mode()
 def run(x,valid):
  # x: B x 4 x 10 x H x W. Mask after normalisation.
  n,_,_,a,b=x.shape
  z=((x.astype(np.float32).clip(0,10000)/10000-mu)/sd)*valid[:,:,None]
  z=np.pad(z.reshape(n,40,a,b),((0,0),(0,0),(0,-a%16),(0,-b%16)),mode='reflect')
  z=torch.from_numpy(z).cuda()
  return torch.stack([net(z)[:,:,:a,:b].argmax(1)<2 for net in nets],1).cpu().numpy()
 return run
def loadchip(k,p,d,kind):
 key,h,url=p['inputs'][d];assert key==f'chips/{k}/{d}.npz'
 with np.load(io.BytesIO(get('external-forest/us-nlcd2021-s2-v1/'+key,h)),allow_pickle=False) as a:
  assert str(a['date'])==d and str(a['kind'])==kind and str(a['source'])==url
  assert a['bands'].tolist()=='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
  assert int(a['epsg'])==p['epsg'] and a['transform'].tolist()==[10,0,p['x'],0,-10,p['y']]
  off=int(a['boa_offset_subtract']);assert off==p['offset_subtract'][d] and off in (0,1000)
  dn=a['dn'];assert dn.shape==(10,264,264) and dn.min()>0
  m=a['scl'];assert m.shape==(264,264)
  if kind=='clear':assert np.isin(m,[4,5,6]).all()
  else:assert not np.isin(m,[0,1,11]).any()
  assert np.array_equal(a['forest_type'],np.isin(a['nlcd'],[41,42,43]))
  return dn.astype(np.float32)-off,m,a['nlcd']
def usa(run):
 ids=json.loads(readobj('dev_selection.json'))['sites']
 sel=json.loads(readobj('selected.json'))
 assert len(set(ids))==64 and [a['site'] for a in sel]==ids
 plans=json.loads(gzip.decompress(readobj('plan')))
 assert len(plans)==1045
 old=json.loads(gzip.decompress(readobj('counts')))
 cases=[];data=[]
 for i,k in enumerate(ids[:4]):
  a=sel[i];p=plans[k];d=a['cloud'][i];e=a['clear'][i]
  row,=[q for q in p['rows'] if q['cloud']==d]
  assert row['season']==season[i] and row['clear']==e==p['clear'][season[i]]
  assert 1<=abs((date.fromisoformat(e)-date.fromisoformat(d)).days)==row['gap']<=30
  x,sc,n=loadchip(k,p,e,'clear');z,sm,n2=loadchip(k,p,d,'cloud')
  mask=np.isin(sm,[8,9,10]);assert np.array_equal(n,n2) and abs(mask.mean()*100-row['cloud_pct'])<1e-7
  y=np.isin(n,[41,42,43])
  desc=f'{k}    {e} / {d}    {mask.mean():.1%} cloud'
  cases.append((desc,[rgb(x),rgb(z),mask,y]));data.append((n,sc,sm,y,mask))
 savepanel(cases,'US  |  Sentinel-2 and NLCD 2021, development examples','Purple: SCL 8/9/10. Green: NLCD forest. RGB uses a fixed stretch.','US_inputs',['Reference','Cloudy','Cloud flag','Forest label'])
 with np.load(io.BytesIO(readobj('clear_00.npz')),allow_pickle=False) as c,np.load(io.BytesIO(readobj('block00.npz')),allow_pickle=False) as b:
  assert c['ids'].tolist()==b['ids'].tolist()==ids[:4]
  assert set(c['names'].tolist())==set(W)
  clear=c['margin'][:,[c['names'].tolist().index(n)for n in names]]>=0
  cloud=b['margin']>=0
  assert np.array_equal(cloud,np.unpackbits(b['pred_bits'],axis=-1,count=264))
  assert np.isfinite(b['margin']).all() and np.isfinite(c['margin']).all()
  rows=[];duals=[]
  for i,k in enumerate(ids[:4]):
   n,sc,sm,y,mask=data[i];full=np.ones_like(mask)
   assert np.array_equal(n,c['nlcd'][i]) and np.array_equal(n,b['nlcd'][i])
   assert np.array_equal(sc,b['scl'][i,0,i]) and np.array_equal(sm,b['scl'][i,1,i])
   assert np.array_equal(clear[i,1],cloud[i,0,0])
   assert [count(z,y,full)for z in clear[i]]==np.array(old[k]['counts'])[0,:3,0].tolist()
   rows.append((k+'    Four-season reference', [y,*clear[i]]))
   duals.append((cases[i][0],[mask,y,clear[i,1],cloud[i,1<<i,0]]))
  savepanel(rows,'US  |  Frozen models, clear references, seed 13','Green: forest. Archived margins thresholded at zero.','US_clear',['Forest label','A','DualSup','CAC'])
  savepanel(duals,'US  |  DualSup, one seasonal observation changed, seed 13','Green: forest. Purple: SCL cloud flag.','US_DualSup',['Cloud flag','Forest label','Reference','Cloudy'])
  if run is None:return
  result=[]
  for i,k in enumerate(ids[:4]):
   p=plans[k];days=sel[i]['clear'];dates=sorted(p['rows'],key=lambda r:(r['gap'],r['cloud']))
   n,sc,sm,y,mask=data[i];x0=np.stack([loadchip(k,p,d,'clear')[0]for d in days])
   stacks=[];masks=[]
   for r in dates:
    x,ss,lab=loadchip(k,p,r['cloud'],'cloud')
    assert np.array_equal(n,lab)
    obs=x0.copy();slot=season.index(r['season']);assert days[slot]==r['clear']
    obs[slot]=x;stacks.append(obs);masks.append(np.isin(ss,[8,9,10]))
   # Recreate original 4-way raw/masked/dropped/attenuated inference batch size.
   # In eval mode each sample is independent. Require matching archived counts.
   pred=np.stack([run(np.repeat(v[None],4,0),np.ones((4,4,264,264),bool))[0] for v in stacks])
   for j,where in enumerate([np.ones_like(masks,dtype=bool),masks]):
    sums=np.sum([[count(z,y,w) for z in pred[r]] for r,w in enumerate(where)],axis=0)
    assert np.array_equal(sums,np.array(old[k]['counts'])[j+2,:3,0]),'US totals mismatch'
   pick=next(j for j,r in enumerate(dates)if r['cloud']==sel[i]['cloud'][i])
   assert np.array_equal(pred[pick,1],cloud[i,1<<i,0])
   result.append((cases[i][0],[mask,y,*pred[pick]]))
  savepanel(result,'US  |  Cloudy dates, frozen replay, seed 13','Replay checked against archived site counts and the DualSup raster.','US_cloudy',['Cloud flag','Forest label','A','DualSup','CAC'])

def france(root,run):
 examples=[];paired=[]
 for a in read('fr_cases.json'):
  roi=a['roi'];f=root/'six'/(roi+'.npz')
  with np.load(f,allow_pickle=False) as obj:
   y,x,c,s,d=[obj[t]for t in ('y','x','c','s','dates')]
  d=d.astype(str);i,j,k=a['index'],a['ref_index'],a['season']
  assert d[i]==a['cloud'] and d[j]==a['ref'] and d[a['base']].tolist()==a['base_dates']
  assert all(d[t]==date0 for t,date0,*_ in a['obs'])
  valid=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
  clear=valid&(c==0)
  flag=valid[i]&(c[i]>=60);assert abs(flag.sum()/valid[i].sum()-a['fraction'])<1e-8
  common=valid[i]&clear[j]
  assert (common&flag).any()
  target=y==1
  label=lambda z:np.where(common,z,2)
  desc=f"{roi}    {d[j]} / {d[i]}    {a['fraction']:.1%} cloud"
  examples.append((desc,[rgb(x[j]),rgb(x[i]),label(flag),label(target)]))
  if run is None:continue
  ids=sorted(set(row[0] for row in a['obs'])|{row[5] for row in a['obs']if row[5] is not None})
  pred={}
  for start in range(0,len(ids),8):
   ix=ids[start:start+8];batch=[];masks=[]
   for t in ix:
    m=int(d[t][4:6])%12//3
    idx=a['base'].copy();idx[m]=t
    vis=(x[idx]!=0).any(1);aux=vis&(c[idx]==0)&(s[idx]<20);aux[m]=vis[m]
    batch.append(x[idx]);masks.append(aux)
   pred.update(zip(ix,run(np.stack(batch),np.stack(masks))))
  for exp,which,zone,name,*truth in a['counts']:
   total=np.zeros(4,np.int64)
   for t,day,slot,b,frac,ref,seen in a['obs']:
    if exp=='overall' and bool(b)!=(which=='cloudy'):continue
    if exp=='pair' and (not b or ref is None):continue
    v=valid[t].copy()
    if exp=='pair':v &= clear[ref]
    if zone=='cloud':v &= c[t]>=60
    if zone=='clear':v &= c[t]==0
    pos=ref if which=='ref' else t
    total+=count(pred[pos][names.index(name)],target,v)
   assert total.tolist()==list(map(int,truth)),(roi,exp,which,zone,name,total,truth)
  for pos,tag in [(j,'Reference'),(i,'Cloudy')]:
   paired.append((roi+'    '+tag+'   '+str(d[pos]),[rgb(x[pos]),label(target),*[label(z)for z in pred[pos]]]))
 savepanel(examples,'France  |  FLAIR-HUB, matched locations','Purple: cloud flag. Green: forest. Grey: outside the common evaluation mask.','FR_inputs',['Reference','Cloudy','Cloud flag','Forest label'])
 if paired:savepanel(paired,'France  |  Matched inputs and frozen replay, seed 13','Green: forest. Grey: excluded. Replay checked against archived region counts.','FR_matched',['RGB','Forest label','A','DualSup','CAC'])
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('area',choices=['us','fr'])
 parser.add_argument('--root',type=Path,default=Path.home()/'flair-direct-seed13')
 parser.add_argument('--out',type=Path,required=True)
 parser.add_argument('--replay',action='store_true')
 args=parser.parse_args()
 out=args.out
 out.mkdir(exist_ok=False,parents=True)
 matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
 run=make_infer(args.root) if args.replay else None
 try:
  if args.area=='us':
   import boto3
   s3=boto3.client('s3',region_name='us-west-2')
   usa(run)
  else:france(args.root,run)
 finally:
  with (out/'verified_reads.csv').open('w',newline='')as fp:
   w=csv.writer(fp);w.writerow(['key','sha256','bytes','request_id']);w.writerows(audit)
