"""US 2021 paired forest, independent of model predictions. Run from ~/eu18."""
import os,sys,json,hashlib,base64,requests,threading,io,boto3,math,random,gzip,time,re,traceback,collections,shutil
from concurrent.futures import ThreadPoolExecutor
from botocore.config import Config
from datetime import date
from pathlib import Path
import numpy as np, rasterio as rio
from rasterio.warp import transform, reproject, transform_bounds
from rasterio.windows import Window,from_bounds
from rasterio.transform import from_origin
from functools import lru_cache
R=Path("us21")
for sub in ['tmp','tiles','sites','obs','issues']:(R/sub).mkdir(parents=True,exist_ok=True)
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/us-nlcd2021-s2-v1/'
host='https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/'
bands='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
s=boto3.client('s3',region_name='us-west-2',config=Config(max_pool_connections=48,retries={'max_attempts':6},read_timeout=40))
def dump(d):return json.dumps(d,separators=(',',':'),allow_nan=False).encode()
def read(f):return json.loads(f.read_bytes())
def atomic(f,data):
 t=f.with_suffix('.tmp');t.write_bytes(data);t.replace(f)
def put(k,data):
 a=dict(Bucket=bucket,Key=prefix+k)
 h=hashlib.sha256(data)
 res=s.put_object(**a,Body=data,ChecksumSHA256=base64.b64encode(h.digest()).decode(),Metadata={'sha256':h.hexdigest()})
 g=s.get_object(**a)
 assert g['ContentLength']==len(data) and g['ETag']==res['ETag'] and g['Body'].read()==data
 return [k,len(data),h.hexdigest(),g['ETag'],res['ResponseMetadata']['RequestId'],g['ResponseMetadata']['RequestId']]
local=threading.local()
def fetch(u,r=None):
 if not hasattr(local,'http'):local.http=requests.Session()
 for i in range(4):
  try:
   z=local.http.get(u,timeout=(6,26),headers={'Range':f'bytes={r[0]}-{r[1]}'} if r else {})
   z.raise_for_status()
   if r:assert z.status_code==206 and len(z.content)==r[1]-r[0]+1
   return z.content
  except Exception:
   if i==3:raise
   time.sleep(1+i)
anchors={k:date(2021,m,15) for k,m in zip(['winter','spring','summer','fall'],[1,4,7,10])}
def season(d):return list(anchors)[(d.month%12)//3]
def dist(a,b):
 n=abs((a-b).days)
 return min(n,365-n)
def dt(u):return date.fromisoformat(u.split('/')[-2].split('_')[2][:8])
def month(tm):
 t,m=tm
 x=fetch(host+f'?list-type=2&prefix=sentinel-2-c1-l2a/{t[:2]}/{t[2]}/{t[3:]}/2021/{m}/&delimiter=/')
 assert b'<IsTruncated>false' in x
 return [host+p.decode()+'SCL.tif' for p in re.findall(rb'<Prefix>([^<]+_L2A/)</Prefix>',x)]
def tiles():
 L=[]
 for zone in range(14,19):
  for e in range(2,8):
   for n in range(34,45):
    (lon,),(lat,)=transform(zone+32600,4326,[e*100000+50000],[n*100000-50000])
    if abs(lon-(zone*6-183))>3.25 or not (-99<lon<-76 and 32<lat<39.9) or lat<31.5+max(0,lon+81)*1.0:continue
    t=str(zone)+'S'+['STUVWXYZ','ABCDEFGH','JKLMNPQR'][zone%3][e-1]+'ABCDEFGHJKLMNPQRSTUV'[(n+(5 if zone%2==0 else 0))%20]
    L.append(t)
 random.Random(13015).shuffle(L)
 return list(dict.fromkeys(['16SEB','17SPV','15SWR','16SFD']+L))
def forest(a):return (a>=41)&(a<=43)
def labels(t,X,Y,epsg):
 pts=np.array(json.loads(gzip.decompress(Path('us_train.geo.gz').read_bytes()))['pts'])
 loc=collections.defaultdict(dict); audit={}
 for ii in range(20):
  for jj in range(20):
   i,j=ii//2,jj//2
   r,c=124+ii%2*512,124+jj%2*512
   id=f'US21_{t}_{ii:02d}{jj:02d}'
   x,y=X+10240*j+c*10,Y-10240*i-r*10
   (lon,),(lat,)=transform(epsg,4326,[x+1320],[y-1320])
   a,b=3*math.floor(lat/3),3*math.floor(lon/3)
   if not 32<=lat<40 or abs(lon-((epsg%100)*6-183))>=2.97 or min(lat-a,a+3-lat,lon-b,b+3-lon)<.024:
    audit[id]='outside_grid';continue
   km=float(111.195*np.hypot(pts[:,1]-lat,(pts[:,0]-lon)*math.cos(math.radians(lat))).min())
   if km<4:audit[id]='near_train_val';continue
   loc[f'N{a:02d}W{-b:03d}'][id]=dict(id=id,x=x,y=y,epsg=epsg,lat=lat,lon=lon,group=[math.floor(lat),math.floor(lon)],km=km,i=i,j=j,r=r,c=c)
 def patch(f,d):
  x,y=d['x'],d['y']
  w=from_bounds(*transform_bounds(epsg,f.crs,x,y-2640,x+2640,y),f.transform)
  win=Window(int(w.col_off)-3,int(w.row_off)-3,math.ceil(w.width)+7,math.ceil(w.height)+7)
  z=np.zeros((264,264),np.uint8)
  reproject(f.read(1,window=win),z,src_transform=f.window_transform(win),src_crs=f.crs,dst_transform=from_origin(x,y,10,10),dst_crs=epsg,resampling=rio.enums.Resampling.nearest)
  return z
 A={};P={};C={}
 with rio.open(R/'tmp/nlcd.tif') as f:
  for g,ls in loc.items():
   for id,d in ls.items():
    z=patch(f,d)
    p=float(100*forest(z).mean())
    if not 20<=p<=85 or np.isin(z,[0,250,255]).any():audit[id]='NLCD';continue
    d.update(nlcd_pct=p,wc_tile=g);A[id]=d;P[id]=z
 for g in sorted({d['wc_tile'] for d in A.values()}):
  u=f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{g}_Map.tif'
  p=R/'tmp'/(g+'.tif')
  if not p.exists():
   if shutil.disk_usage(R).free<5e9:
    for old in sorted((R/'tmp').glob('N*W*.tif'),key=lambda f:f.stat().st_mtime)[:8]:old.unlink()
   atomic(p,fetch(u))
  with rio.open(p) as f:
   for id,d in list(A.items()):
    if d['wc_tile']!=g:continue
    z=patch(f,d)
    pct=float(100*(z==10).mean())
    if not 20<=pct<=85 or not z.min():audit[id]='WorldCover';del A[id];del P[id];continue
    d.update(tree_pct=pct);P[id]=np.stack((P[id],z))
    C[id]=np.stack((forest(P[id][0]),z==10)).reshape(2,132,2,132,2).sum((2,4))
 return A,P,C,audit
def check(z,c):
 if z.shape!=(132,132) or z.min()<2 or z.max()>10:return
 if z.min()>=4 and z.max()<=6:return 'clear'
 if z.max()<8:return
 cl=(z>=8)&(z<=10);p=float(cl.mean()*100)
 if not 10<=p<=75:return
 counts=[int(((a==v)&cl).sum()) for a in c for v in [4,0]]
 if min(counts)>=100:return dict(cloud_pct=p,forest_cells20=counts[0],nonforest_cells20=counts[1],wc_tree_cells20=counts[2],wc_other_cells20=counts[3])
def choose(obs):
 clears={};rows=[]
 for k,ref in anchors.items():
  dates=sorted(q for q in obs if season(q)==k)
  def paired(q):
   return sorted([b for b in dates if obs[b][1]!='clear' and 1<=abs((q-b).days)<=30],key=lambda b:(abs((q-b).days),b))[:3]
  options=[q for q in dates if obs[q][1]=='clear' and dist(q,ref)<=30]
  if not options:return 'missing_'+k
  q=min(options,key=lambda a:(-len(paired(a)),dist(a,ref),a))
  clears[k]=[str(q),obs[q][0]]
  for b in paired(q):rows.append(dict(season=k,clear=str(q),cloud=str(b),gap=abs((q-b).days),clear_scl=obs[q][0],cloud_scl=obs[b][0],**obs[b][1]))
 return dict(anchors=clears,rows=rows) if rows else 'no_pairs'
def scan(t,pool):
 urls=sorted(set(sum(pool.map(month,[(t,m) for m in range(1,13)]),[])))
 if not urls:return dict(tile=t,sites=[],images=0,audit={'empty':400})
 with rio.MemoryFile(fetch(urls[0])) as m,m.open() as f:
  X,Y=f.bounds.left,f.bounds.top;epsg=f.crs.to_epsg()
 assert epsg==32600+int(t[:2])
 A,P,C,audit=labels(t,X,Y,epsg)
 print(time.ctime(),t,'land eligible',len(A),'dates',len(urls),flush=True)
 observations={id:{} for id in A}
 def scl(u):
  with rio.MemoryFile(fetch(u)) as m,m.open() as f:
   assert f.transform==from_origin(X,Y,20,20) and f.crs.to_epsg()==epsg and f.shape==(5490,5490)
   z=f.read(1)
  out={}
  for id,d in A.items():
   i,j=d['i']*512+d['r']//2,d['j']*512+d['c']//2
   v=check(z[i:i+132,j:j+132],C[id])
   if v:out[id]=v
  return u,out
 if A:
  for u,out in pool.map(scl,urls):
   for id,v in out.items():observations[id].setdefault(dt(u),(u,v))
 passed={}
 for id,d in A.items():
  a=choose(observations[id])
  if isinstance(a,str):audit[id]=a;continue
  passed[id]=dict(**d,**a)
 ids=sorted(passed,key=lambda q:hashlib.sha256(q.encode()).digest())
 use=ids[:40]
 for q in ids:audit[q]='candidate' if q in use else 'tile_cap'
 assert len(audit)==400
 labels_hash=None
 if use:
  buf=io.BytesIO();np.savez_compressed(buf,**{q:P[q] for q in use})
  labels_hash=put('labels/'+t+'.npz',buf.getvalue())
 return dict(tile=t,sites=[passed[q] for q in use],images=sum(4+len(passed[q]['rows']) for q in use),audit=audit,labels=labels_hash,dates=urls)
def run(limit):
 put('protocol/us_scan.py',Path(__file__).read_bytes())
 put('protocol/us_train.geo.gz',Path('us_train.geo.gz').read_bytes())
 tl=tiles()
 put('protocol/tiles.json',dump(tl))
 with ThreadPoolExecutor(10) as pool:
  counts=collections.Counter()
  for t in tl[:limit]:
   f=R/'tiles'/(t+'.json')
   if not f.exists():
    try:
     a=scan(t,pool);b=dump(a);put('screen/'+t+'.json',b);atomic(f,b)
    except Exception as ex:
     traceback.print_exc();counts['failed']+=1
     if counts['failed']>=4 and not counts['tiles']:raise
     continue
   a=read(f);counts.update(tiles=1,sites=len(a['sites']),images=a['images'])
   print(time.ctime(),t,len(a['sites']),a['images'],dict(counts),flush=True)
   put('screen/progress.json',dump(counts))
   if counts['sites']>=1080 and counts['images']>=10750:break
 if limit>=len(tl):
  put('screen/complete.json',dump(counts));atomic(R/'scanned.json',dump(counts))
if __name__=='__main__':run(int(sys.argv[1]))
