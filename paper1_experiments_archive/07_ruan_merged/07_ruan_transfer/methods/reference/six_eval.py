import csv,json,time,hashlib,tarfile,io,warnings,sys,gzip
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
import flair_zeroAudit as B
from datetime import datetime
P=Path('six'); O=P/'out'; O.mkdir(exist_ok=True)
torch.set_num_threads(2)
assert B.digest('formal_manifest.json')==B.MANIFEST
manifest=json.load(open('formal_manifest.json'))
M={}
duals=['5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2','5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0','6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b']
for folder,hh in json.load(open('matched_weight_hashes.json')).items():
 p=Path(folder); seed=int(next(iter(hh))[-2:])
 norm=p/'norm_stats.json'; n=json.loads(norm.read_text(encoding='utf-8-sig'))
 assert B.digest(norm)=='bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0'
 assert n['season_order']==['DJF','MAM','JJA','SON'] and n['band_order']=='B2 B3 B4 B5 B6 B7 B8 B8A B11 B12'.split()
 mu,sd=[np.array(n[k],np.float32) for k in ('mean','std')]
 for name,sha in {**hh,'DualSup'+str(seed):duals[seed-13]}.items():
  w=(P if name.startswith('Dual') else p)/(name+'.pt')
  assert B.digest(w)==sha
  ck=torch.load(w,weights_only=True,map_location='cpu')
  assert ck['provenance']['norm_stats_sha256']==B.digest(norm) and int(ck['seed'])==20261100+seed
  model=B.ForestUNet(**ck['model_config']);model.load_state_dict(ck['state_dict'])
  M[name]=model.eval().cuda()
assert len(M)==9
print('9 VERIFIED',list(M))
flags=np.array([[(i>>j)&1 for j in range(4)] for i in range(1,16)],np.float32)
def variants(a):
 return (a.reshape(1,4,10,*a.shape[-2:])*flags[:,:,None,None,None]).reshape(15,40,*a.shape[-2:])
@torch.inference_mode()
def predict(a):
 z=torch.from_numpy(a).cuda()
 return torch.stack([net(z).argmax(1)<2 for net in M.values()]).cpu().numpy()
def counts(out,k,p,y,v):
 if not v.any():return
 z=p[:,v];t=y[v]==1
 tp=(z&t).sum(1);fp=z.sum(1)-tp;fn=t.sum()-tp
 out[k]+=np.stack([tp,fp,fn,np.full(len(M),v.sum())],1)
def save(out,path):
 tmp=path.with_suffix('.tmp')
 with tmp.open('w') as f:
  w=csv.writer(f)
  for key,a in out.items():
   for model,row in zip(M,a):w.writerow([*key,model,*row])
 tmp.replace(path)
def new():return defaultdict(lambda:np.zeros((9,4),np.int64))
def pad(a,mode='reflect',border=0):
 h,w=a.shape[-2:]
 return np.pad(a,((0,0),(border,border+(-h)%16),(border,border+(-w)%16)),mode=mode)
def norm(a,k):return (a.astype(np.float32).clip(0,10000)/10000-mu[k,:,None,None])/sd[k,:,None,None]
def target(roi):
 path=O/(roi+'.csv')
 if path.exists():return
 with np.load(P/(roi+'.npz')) as f:y,x,c,s,dates=[f[k] for k in ('y','x','c','s','dates')]
 h,w=y.shape; out=new()
 d={str(a):i for i,a in enumerate(dates)}
 days=np.array(dates.tolist(),dtype='U8')
 days=np.array([datetime.strptime(a,'%Y%m%d').toordinal() for a in days])
 seasons=np.array([B.season(a) for a in dates])
 valid=(x!=0).any(1)&(c<=100)&(s<20)
 clean=valid&(c==0)
 def build(i):
  a=np.zeros((4,10,h,w),np.float32);ok=np.zeros((4,h,w),bool)
  dist=abs(days-days[i])
  for k in range(4):
   if k==seasons[i]:
    a[k]=norm(x[i],k)*((x[i]!=0).any(0));ok[k]=clean[i];continue
   ids=[j for j in np.argsort(dist,kind='stable') if seasons[j]==k and dist[j]<=365]
   if not ids:continue
   good=clean[ids];good &= good.cumsum(0)<=3
   ok[k]=good.any(0)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    b=np.nanmedian(np.where(good[:,None],x[ids].astype(np.float32),np.nan),0)
   a[k]=norm(np.nan_to_num(b),k)*ok[k]
  return a.reshape(40,h,w),ok.all(0)
 refs=sorted(r['date'] for r in manifest['records'] if r['partition']=='test' and r['roi']==roi and r['view']=='clear')
 area=valid&(y>=0);frac=(area&(c>=60)).sum((1,2))/np.maximum(1,area.sum((1,2)))
 eligible=area.sum((1,2))>=max(1,.65*(y>=0).sum())
 old=any(r['roi']==roi for r in manifest['records'])
 prefix='old' if old else 'new'
 if old:
  yy,dd,xx,cc,ss=B.flair.load('test',roi)
  assert np.array_equal(yy,y)
  for date,j in dd.items():
   i=d[date];assert np.array_equal(x[i],xx[j]) and np.array_equal(c[i],cc[j]) and np.array_equal(s[i],ss[j])
 if not refs and not old:
  choices=np.flatnonzero(eligible&(frac<.05))
  if len(choices):refs=[str(dates[min(choices,key=lambda i:(frac[i],-clean[i].sum(),i))])]
 for date in refs:
  i=d[date];a,full=build(i);v=area[i]
  inputs=[pad(a),pad(a,'constant'),pad(a,'edge')]
  if old and date in dd:
   b=B.candidate_inputs(date,dd,xx,cc,ss,mu,sd)[0][2,:,:h,:w]
   inputs.append(pad(b))
  for sign in [-1,1]:
   b=a.reshape(4,10,h,w)
   b=np.where((b!=0).any(1,keepdims=True),b+sign*.01/sd[:,:,None,None],0)
   inputs.append(pad(b.reshape(a.shape)))
  tags=['full','zero','edge']+(['legacy'] if len(inputs)==6 else [])+['offset_minus01','offset_plus01']
  pp=predict(np.stack(inputs))[:,:,:h,:w]
  for j,t in enumerate(tags):
   counts(out,(prefix,'reference',t),pp[:,j],y,v)
   counts(out,(prefix,'strict',t),pp[:,j],y,v&clean[i])
  # Shifted overlapping windows retain real within-ROI neighbors.
  canvas=pad(a,border=32)
  center=predict(canvas[None])[:,0,32:32+h,32:32+w]
  counts(out,(prefix,'reference','halo32'),center,y,v)
  if min(h,w)>=64:
   tiles=[(r,q) for r in range(0,h-63,32) for q in range(0,w-63,32)]
   preds=predict(np.stack([a[:,r:r+64,q:q+64] for r,q in tiles]))
   for j,(r,q) in enumerate(tiles):
    sl=np.s_[r+16:r+48,q+16:q+48]
    for tag,z in [('tile',preds[:,j,16:48,16:48]),('neighbors',pp[:,0,sl[0],sl[1]])]:
     counts(out,(prefix,'context',tag),z,y[sl],v[sl])
  if (v&full).any():
   pred=predict(variants(inputs[0]))[:,:,:h,:w]
   for j in range(15):counts(out,(prefix,'seasons',str(j+1)),pred[:,j],y,v&full)
 # closest same-season pair per cloud coverage bin, no label scores used
 pairs={}
 for i in np.flatnonzero(eligible&(frac<.05)):
  for j in np.flatnonzero(eligible&(frac>=.05)&(seasons==seasons[i])&(abs(days-days[i])<=30)):
   k=int(np.searchsorted([.2,.4,.6,.8],frac[j],side='right'))
   pair=(abs(days[i]-days[j]),frac[i],i,j)
   if k not in pairs or pair<pairs[k]:pairs[k]=pair
 for k,(_,_,i,j) in pairs.items():
  a,full=build(i);b=a.copy();l=seasons[i]*10
  b[l:l+10]=norm(x[j],seasons[i])*(x[j]!=0).any(0)
  pred=predict(np.stack([pad(a),pad(b)]))[:,:,:h,:w]
  v=area[j]&clean[i]
  for sub,mask in [('all',v),('cloud',v&(c[j]>=60)),('clear',v&(c[j]==0)),('fullcloud',v&full&(c[j]>=60))]:
   for z,name in enumerate(['ref','real']):
    counts(out,(prefix,'pair_'+sub,name),pred[:,z],y,mask)
    counts(out,(prefix,'bin'+str(k+1)+'_'+sub,name),pred[:,z],y,mask)
  with (O/(roi+'.pairs')).open('a') as f:print(dates[i],dates[j],frac[j],k+1,file=f)
 save(out,path)
def source(file,rs):
 path=O/(file.stem+'.csv')
 if path.exists():return
 out=new()
 with tarfile.open(file) as tar:
  for r in rs:
   raw=tar.extractfile(r['archive_member']).read()
   assert hashlib.sha256(raw).hexdigest()==r['npz_sha256']
   with np.load(io.BytesIO(raw)) as f:
    x,o,v,y=[f[k] for k in ('s2','observation_mask','valid_pixel_mask','labels')]
   assert np.array_equal(v,(y!=0)&o.any((0,3)))
   a=np.where(o,(x-mu[:,None,None,:])/sd[:,None,None,:],0).transpose(0,3,1,2).reshape(40,128,128)
   pred=predict(variants(a));full=v&o.all((0,3))
   for j in range(15):counts(out,('source:'+r['block_id'],'seasons',str(j+1)),pred[:,j],y<=2,full)
   counts(out,('source:'+r['block_id'],'reference','full'),pred[:,-1],y<=2,v)
 save(out,path)
if __name__=='__main__':
 targets=sorted(json.load(gzip.open('six_meta.gz','rt'))[0])
 files=defaultdict(list)
 for r in csv.DictReader(open(P/'val.csv')):files[P/'val'/Path(r['archive_key']).name].append(r)
 assert sum(map(len,files.values()))==2000
 for i in range(max(len(targets),len(files))):
  if i<len(targets):
   roi=targets[i]
   if not (O/(roi+'.csv')).exists():(O/(roi+'.pairs')).unlink(missing_ok=True)
   if (P/(roi+'.npz')).exists():target(roi)
  if i<len(files):
   file=sorted(files)[i]
   if file.exists():source(file,files[file])
  if i%20==0:print('PROGRESS',i,len(list(O.glob('*.csv'))),flush=True)
 assert len(list(O.glob('*.csv')))==len(targets)+len(files)
 print('INFERENCE_COMPLETE')

