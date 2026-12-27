import os,sys,hashlib,io,json,csv,time,collections,concurrent.futures,zipfile,functools,datetime,re,urllib.request
from pathlib import Path
import boto3,numpy as np
root=Path.home()/'eu18'
out=root/'zero_v1';out.mkdir(exist_ok=True)
os.chdir(Path.home()/'flair-direct-seed13');sys.path.insert(0,os.getcwd())
import six_eval as E
s3=boto3.client('s3',region_name='us-west-2')
B='paper1-forty-20261125-7a4c';P='external-forest/ssl4eo-eu-forest-2018-v1/'
sha=lambda b:hashlib.sha256(b).hexdigest()
def put(name,b):
 key=P+out.name+'/'+name
 r=s3.put_object(Bucket=B,Key=key,Body=b,Metadata={'sha256':sha(b)})
 h=s3.head_object(Bucket=B,Key=key)
 assert h['ContentLength']==len(b) and h['Metadata']['sha256']==sha(b)
 if name.endswith('.zip'):assert sha(s3.get_object(Bucket=B,Key=key)['Body'].read())==sha(b)
 return [key,len(b),sha(b),r['ETag'],r['ResponseMetadata']['RequestId']]
names=list(E.M)
def audit():
 log={}
 for name in names:
  seed=int(name[-2:]);w=(Path('six') if name.startswith('Dual') else Path('forty-zero'+('' if seed==13 else str(seed))))/(name+'.pt')
  c=E.torch.load(w,map_location='cpu',weights_only=True)
  log[name]=[str(w),sha(w.read_bytes()),int(c['seed']),c['provenance']['norm_stats_sha256']]
 assert len({a[1] for a in log.values()})==9
 (out/'weights.json').write_text(json.dumps(log,indent=2))
 for p in [out/'weights.json',Path('six_eval.py'),Path('forty-zero/forty_zero_forest_unet.py'),Path('forty-zero/norm_stats.json'),root/'eu_geo.csv.ready',root/'eu_eval.py',root/'eu_summary.py']:
  print(put(p.name,p.read_bytes()),flush=True)
 with E.torch.inference_mode():
  for m in E.M.values():
   y=m(E.torch.zeros((1,40,272,272),device='cuda'));assert tuple(y.shape)==(1,8,272,272) and E.torch.isfinite(y).all()
 print('AUDIT_OK',flush=True)
K=['winter','spring','summer','fall']
def read(p):return list(csv.DictReader(open(root/p,encoding='utf-8-sig')))
def plan():
 geo={r['id']:r for r in read('eu_geo.csv.ready')}
 receipts={r[0]:r[2] for r in csv.reader(open(root/'receipts.csv')) if len(r)==5}
 aux={a[0]:a[2] for a in map(json.loads,open(root/'aux.jsonl')) if a[1]=='ok'}
 groups=collections.defaultdict(list)
 for r in read('s3_paired.csv'):groups[r['id']].append(r)
 result={};reject=collections.Counter()
 for x,rr in sorted(groups.items()):
  if float(geo[x]['nearest_km_capped_10'])<4:reject['geo']+=1;continue
  inputs={};clear={};chosen={}
  for r in sorted(rr,key=lambda q:(int(q['gap']),q['cloud'],q['clear'])):
   k=r['season'];chosen.setdefault(k,r);clear.setdefault(k,r['clear'])
   for t in ['clear','cloud']:
    key='chips/'+x+'/'+r[t]+'.npz'
    inputs[r[t]]=[key,receipts[key],r[t+'_scl']]
  for k,(d,receipt,url) in aux.get(x,{}).items():
   if out.name=='zero_v1' and k not in clear:inputs[d]=['aux/'+receipt[0],receipt[2],url];clear[k]=d
  if out.name=='zero_v1' and set(clear)!=set(K):reject['missing_clear_season']+=1;continue
  result[x]=dict(group=geo[x]['geo_group'],clear=clear,inputs=inputs,rows=rr)
 print('PLAN',len(result),reject,flush=True)
 b=json.dumps(result,sort_keys=True).encode();(out/'plan.json').write_bytes(b);put('plan.json',b)
 assert result
 return result
@functools.lru_cache(9000)
def offset(url):
 assert url.startswith(('https://sentinel-cogs.s3.us-west-2.amazonaws.com/','https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/'))
 item=url.split('/')[-2]
 with urllib.request.urlopen(url.replace('SCL.tif',item+'.json'),timeout=25) as f:m=json.load(f)
 props=m['properties']
 if props.get('earthsearch:boa_offset_applied') is True:return 0
 values=set()
 for a in m['assets'].values():
  if a['href'].split('/')[-1] not in [v+'.tif' for v in 'B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()]:continue
  t=a.get('raster:bands',[{}])[0]
  assert t.get('scale',.0001)==.0001
  values.add(int(round(-10000*t.get('offset',0))))
 assert len(values)==1 and values<={0,1000},(item,values)
 return values.pop()
def load(row):
 ims={};masks={};offs={};y=None
 for d,(key,h,url) in row['inputs'].items():
  data=s3.get_object(Bucket=B,Key=P+key)['Body'].read()
  assert sha(data)==h
  with np.load(io.BytesIO(data)) as a:
   assert str(a['date'])==d and str(a['source'])==url and list(a['bands'])=='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
   if y is None:y=a['forest_type'];tr=a['transform'];epsg=int(a['epsg'])
   assert np.array_equal(y,a['forest_type']) and np.array_equal(tr,a['transform']) and epsg==int(a['epsg'])
   offs[d]=offset(url);masks[d]=a['scl'];dn=a['dn'];assert dn.shape==(10,264,264) and dn.min()>0
   ims[d]=E.norm(dn.astype(np.float32)-offs[d],int(d[5:7])%12//3)
 for k,d in row['clear'].items():assert np.isin(masks[d],[4,5,6]).all() and K[int(d[5:7])%12//3]==k
 return ims,masks,y,offs
def score(row,stuff):
 ims,masks,y,offs=stuff
 single=out.name=='single_v1'
 if single:ims[None]=np.zeros_like(next(iter(ims.values())))
 base=(None,)*4 if single else tuple(row['clear'][k] for k in K)
 tests=[];multi={}
 for r in sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])):
  i=K.index(r['season']);s,t=r['clear'],r['cloud']
  assert int(t[5:7])%12//3==i and int(s[5:7])%12//3==i
  assert np.isin(masks[s],[4,5,6]).all()
  a=list(base);a[i]=s;b=a.copy();b[i]=t
  tests.append((tuple(a),tuple(b),r));multi.setdefault(i,t)
 combos={}
 for code in range(1,1 if single else 16):
  idx=[j for j in range(4) if code>>j&1]
  if all(i in multi for i in idx):combos[code]=tuple(multi.get(i) if i in idx else base[i] for i in range(4))
 keys=list(dict.fromkeys(([] if single else [base])+[k for a,b,r in tests for k in [a,b]]+list(combos.values())))
 pred={}
 for j in range(0,len(keys),4):
  chunk=keys[j:j+4];a=np.stack([E.pad(np.concatenate([ims[d] for d in q])) for q in chunk])
  z=E.predict(a)[:,:,:264,:264]
  for i,q in enumerate(chunk):pred[q]=z[:,i]
 res={};one=np.ones(y.shape,bool);positive=y>0
 def add(key,q,mask=one):
  if not mask.any():return
  p=pred[q][:,mask];t=positive[mask]
  tp=(p&t).sum(1)
  v=np.stack([tp,p.sum(1)-tp,t.sum()-tp,np.repeat(mask.sum(),9)],axis=1)
  res[key]=res.get(key,0)+v
 if not single:add('clear',base)
 for a,b,r in tests:
  z=masks[r['cloud']];c=np.isin(z,[8,9,10])
  assert .1<=c.mean()<=.75
  group=str(np.searchsorted([20,40,60],100*c.mean(),side='right'))
  add('clear' if single else 'paired_clear_all',a);add('cloudy',b);add('covered',b,c);add('reference',a,c);add('sunlit',b,np.isin(z,[4,5,6]));add('shadow',b,z==3)
  for part,mask in [('all',one),('covered',c)]:
   add('bin'+group+'_'+part,b,mask);add('bin'+group+'_ref_'+part,a,mask)
  for t in (1,2):
   add('recall_type'+str(t),b,c&(y==t));add('ref_type'+str(t),a,c&(y==t))
 for n in range(1,len(multi)+1):
  for code,q in combos.items():
   if code.bit_count()==n:add('multi'+str(len(multi))+'_'+str(n),q)
 if not single:add('multi'+str(len(multi))+'_0',base)
 return dict(metrics={k:v.tolist() for k,v in res.items()},offsets=offs,group=row['group'])
def run():
 assert json.loads((root/'state.json').read_text())['completed']
 plans=plan()
 with concurrent.futures.ThreadPoolExecutor(8) as pool:
  jobs=list(plans.items())
  for j in range(0,len(jobs),16):
   todo=[(x,p) for x,p in jobs[j:j+16] if not (out/(x+'.json')).exists()]
   for x,p,f in [(x,p,pool.submit(load,p)) for x,p in todo]:
    try:stuff=f.result()
    except Exception:
     time.sleep(2);stuff=load(p)
    result=score(p,stuff);b=json.dumps(result).encode()
    put('counts/'+x+'.json',b);(out/(x+'.json')).write_bytes(b)
   print('RUN',min(len(jobs),j+16),len(jobs),flush=True)
 import eu_summary
 eu_summary.finish(out,plans,names,put)

if __name__=='__main__':
 audit()
 if '--audit' in sys.argv:sys.exit()
 run()
 out=root/'single_v1';out.mkdir(exist_ok=True)
 for name in ['weights.json']:
  data=(root/'zero_v1'/name).read_bytes();(out/name).write_bytes(data);put(name,data)
 run()
