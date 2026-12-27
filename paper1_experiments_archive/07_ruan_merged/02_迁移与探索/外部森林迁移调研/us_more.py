"""Denser disjoint grid for remaining US areas, same spectral and temporal tests."""
from us_full import *
import itertools
def expanded():
 extra=[]
 for zone in (10,11,14,15,16,17,18,19):
  for e in range(2,8):
   for n in range(31,54):
    (lon,),(lat,)=transform(zone+32600,4326,[e*100000+50000],[n*100000-50000])
    if abs(lon-(zone*6-183))>3.2:continue
    # train/validation coordinates supplied in [-105,-70] x [25,43] only
    if not (-102<lon<-71 and 27.6<lat<42.28):continue
    if not (lat>=39 or (lat<=32.5 and ((lon<-81 and lon>-84) or (lon<-86 and lat>29)))):continue
    letter='R' if lat<32 else ('S' if lat<40 else 'T')
    t=str(zone)+letter+['STUVWXYZ','ABCDEFGH','JKLMNPQR'][zone%3][e-1]+'ABCDEFGHJKLMNPQRSTUV'[(n+(5 if zone%2==0 else 0))%20]
    extra.append(t)
 random.Random(913).shuffle(extra)
 return list(dict.fromkeys(tiles()+extra))
def labels(t,X,Y,epsg,allowed):
 pts=np.array(json.loads(gzip.decompress(Path('us_train.geo.gz').read_bytes()))['pts'])
 loc=collections.defaultdict(dict); audit={}
 for ii in range(29):
  for jj in range(29):
   i,j=ii//3,jj//3
   r,c=40+ii%3*340,40+jj%3*340
   id=f'US21_{t}_{ii:02d}{jj:02d}'
   if (ii,jj) not in allowed:
    audit[id]='no_four_clear';continue
   x,y=X+10240*j+c*10,Y-10240*i-r*10
   (lon,),(lat,)=transform(epsg,4326,[x+1320],[y-1320])
   a,b=3*math.floor(lat/3),3*math.floor(lon/3)
   if not (-104<lon<-70.1 and 25.1<lat<42.9) or not (dict(R=(24,32),S=(32,40),T=(40,48))[t[2]][0]+.02<=lat<dict(R=(24,32),S=(32,40),T=(40,48))[t[2]][1]-.02) or abs(lon-((epsg%100)*6-183))>=2.97 or min(lat-a,a+3-lat,lon-b,b+3-lon)<.024:
    audit[id]='outside_grid';continue
   km=float(111.195*np.hypot(pts[:,1]-lat,(pts[:,0]-lon)*math.cos(math.radians(lat))).min())
   if km<4:audit[id]='near_train_val';continue
   loc[f'N{a:02d}W{-b:03d}'][id]=dict(id=id,x=x,y=y,epsg=epsg,lat=lat,lon=lon,group=[math.floor(lat),math.floor(lon)],km=km,i=i,j=j,r=r,c=c)
 def patch(f,d):
  x,y=d['x'],d['y']
  w=from_bounds(*transform_bounds(epsg,f.crs,x,y-2640,x+2640,y),f.transform)
  win=Window(int(w.col_off)-3,int(w.row_off)-3,math.ceil(w.width)+7,math.ceil(w.height)+7)
  z=np.zeros((264,264),np.uint8)
  if min(win.col_off,win.row_off)<0 or win.col_off+win.width>f.width or win.row_off+win.height>f.height:return z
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

pos=np.array([i//3*512+20+i%3*170 for i in range(29)])
def fast(t,pool):
 urls=sorted(set(sum(pool.map(month,[(t,m) for m in range(1,13)]),[])))
 if not urls:return dict(tile=t,sites=[],images=0,audit={'empty':841})
 X=Y=epsg=None
 potential=set(itertools.product(range(29),repeat=2))
 data={}
 def decode(u):
  raw=fetch(u)
  with rio.MemoryFile(raw) as m,m.open() as f:
   assert f.shape==(5490,5490) and f.transform==from_origin(f.bounds.left,f.bounds.top,20,20) and f.crs.to_epsg()==32600+int(t[:2])
   xy=(f.bounds.left,f.bounds.top,f.crs.to_epsg());z=f.read(1)
  # Keep the exact 132x132 native SCL patch. Vectorized clear check via min/max along both axes.
  lows=np.minimum.reduceat(z,np.column_stack((pos,pos+132)).ravel(),axis=0)[::2]
  highs=np.maximum.reduceat(z,np.column_stack((pos,pos+132)).ravel(),axis=0)[::2]
  ok=(np.minimum.reduceat(lows,np.column_stack((pos,pos+132)).ravel(),axis=1)[:,::2]>=4)&(np.maximum.reduceat(highs,np.column_stack((pos,pos+132)).ravel(),axis=1)[:,::2]<=6)
  return raw,xy,ok
 for k in ['spring','winter','summer','fall']:
  us=[u for u in urls if season(dt(u))==k and dist(dt(u),anchors[k])<=30]
  ok=np.zeros((29,29),bool)
  for u,(raw,xy,q) in zip(us,pool.map(decode,us)):
   if X is None:X,Y,epsg=xy
   assert xy==(X,Y,epsg)
   ok|=q;data[u]=(raw,q)
  potential&=set(zip(*np.nonzero(ok)))
  if not potential:return dict(tile=t,sites=[],images=0,audit={'no_four_clear':841},dates=urls)
 A,P,C,audit=labels(t,X,Y,epsg,potential)
 print(time.ctime(),t,'eligible',len(A),'dates',len(urls),flush=True)
 observations={id:{} for id in A}
 def inspect(u):
  raw=data[u][0] if u in data else fetch(u)
  with rio.MemoryFile(raw) as m,m.open() as f:
   assert f.transform==from_origin(X,Y,20,20) and f.crs.to_epsg()==epsg and f.shape==(5490,5490)
   z=f.read(1)
  out={}
  for id,d in A.items():
   i,j=d['i']*512+d['r']//2,d['j']*512+d['c']//2
   v=check(z[i:i+132,j:j+132],C[id])
   if v:out[id]=v
  return u,out
 if A:
  for u,out in pool.map(inspect,urls):
   for id,v in out.items():observations[id].setdefault(dt(u),(u,v))
 passed={}
 for id,d in A.items():
  a=choose(observations[id])
  if isinstance(a,str):audit[id]=a;continue
  passed[id]=dict(**d,**a)
 ids=sorted(passed,key=lambda q:hashlib.sha256(q.encode()).digest())
 use=ids[:40]
 for q in ids:audit[q]='candidate' if q in use else 'tile_cap'
 assert len(audit)==841
 labels_hash=None
 if use:
  buf=io.BytesIO();np.savez_compressed(buf,**{q:P[q] for q in use})
  labels_hash=put('labels/'+t+'.npz',buf.getvalue())
 return dict(tile=t,sites=[passed[q] for q in use],images=sum(4+len(passed[q]['rows']) for q in use),audit=audit,labels=labels_hash,dates=urls)

def progress():
 count=collections.Counter()
 for f in (R/'tiles').glob('*.json'):
  a=read(f);count.update(tiles=1,sites=len(a['sites']),images=a['images'])
 return count
def run():
 put('protocol/us_more.py',Path(__file__).read_bytes())
 order=expanded()
 put('protocol/extended_grid.json',dump(order))
 qa_path=R/'checkpoint_target.json'
 target_verified=qa_path.is_file() and read(qa_path)['target_met'] is True
 # Collect a reserve for invalid bands. Refuse to lower screening requirements.
 with ThreadPoolExecutor(9) as pool:
  for turn in range(2):
   for t in order:
    f=R/'tiles'/(t+'.json')
    if f.exists():continue
    counts=progress()
    if target_verified or (counts['sites']>=1360 and counts['images']>=14800):break
    try:
     a=fast(t,pool);b=dump(a);put('screen/'+t+'.json',b);atomic(f,b)
     counts.update(tiles=1,sites=len(a['sites']),images=a['images'])
     print(time.ctime(),t,len(a['sites']),a['images'],dict(counts),flush=True)
     put('screen/progress.json',dump(counts))
    except Exception:traceback.print_exc()
 counts=progress()
 counts['unscanned_tiles']=len(order)-counts['tiles']
 counts['target_verified']=target_verified
 put('screen/complete.json',dump(counts));atomic(R/'scanned.json',dump(counts))
if __name__=='__main__':run()
