"""Publish only disjoint sites after checking S3, recording exact counts."""
from us_full import *
import csv
def table(rows,cols):
 b=io.StringIO()
 w=csv.DictWriter(b,fieldnames=cols)
 w.writeheader();w.writerows(rows)
 return b.getvalue().encode('utf-8-sig')
def get(k):
 return s.get_object(Bucket=bucket,Key=prefix+k)['Body'].read()
def audit(stage,release):
 summary=json.loads(get(stage+'/summary.json'))
 files={}
 for k,n,h,*_ in summary['artifacts']:
  b=get(k)
  assert len(b)==n and hashlib.sha256(b).hexdigest()==h
  files[k.split('/')[-1]]=b
 plan=json.loads(gzip.decompress(files['plan.json.gz']))
 receipts=list(csv.DictReader(io.StringIO(files['receipts.csv'].decode())))
 assert len(plan)==summary['sites'] and len(receipts)==summary['observations']
 lookup={a['relative_key']:a for a in receipts}
 assert len(lookup)==len(receipts)
 xy=[];exclude={};keep={};sites=[];cloud=[];used=[];ticks=set();uids=set();urls=set()
 src=json.loads(gzip.decompress(get('protocol/us_train.geo.gz')))
 pts=np.array(src['pts'])
 assert src['train_rows']==160191 and src['validation_rows']==19661
 for id in sorted(plan):
  a=plan[id];x,y,e=a['x'],a['y'],a['epsg']
  (lon,),(lat,)=transform(e,4326,[x+1320],[y-1320])
  assert abs(lon-a['lon'])+abs(lat-a['lat'])<1e-7 and 25.05<lat<42.95 and -104.95<lon<-70.05
  dist_km=111.195*np.hypot(pts[:,1]-lat,(pts[:,0]-lon)*math.cos(math.radians(lat))).min()
  assert dist_km>=4 and 20<=a['nlcd_pct']<=85 and 20<=a['tree_pct']<=85
  overlap=next((oid for ox,oy,oe,oid in xy if oe==e and abs(ox-x)<2640 and abs(oy-y)<2640),None)
  if overlap:
   exclude[id]=overlap
   continue
  xy.append((x,y,e,id));keep[id]=a
  assert set(a['clear'])==set(anchors)
  for k,v in a['clear'].items():
   d=date.fromisoformat(v)
   assert d.year==2021 and season(d)==k and dist(anchors[k],d)<=30
  q_dates=set(a['clear'].values())
  assert len(q_dates)==4 and a['rows']
  count=collections.Counter()
  for q in a['rows']:
   k=q['season'];count[k]+=1
   assert q['id']==id and a['clear'][k]==q['clear']
   day=date.fromisoformat(q['cloud'])
   assert day.year==2021 and season(day)==k and 1<=abs((day-date.fromisoformat(q['clear'])).days)==q['gap']<=30
   assert 10<=q['cloud_pct']<=75 and min(q[j] for j in ['forest_cells20','nonforest_cells20','wc_tree_cells20','wc_other_cells20'])>=100
   assert q['cloud'] not in q_dates
   assert all(a['inputs'][q[j]][2]==q[j+'_scl'] for j in ['clear','cloud'])
   q_dates.add(q['cloud']);cloud.append(q)
  assert max(count.values())<=3 and q_dates==set(a['inputs'])
  for day,(key,h,url) in a['inputs'].items():
   r=lookup[key]
   assert key==f'chips/{id}/{day}.npz' and r['sha256']==h and r['get_request'] and r['put_request']
   assert str(dt(url))==day and a['offset_subtract'][day] in (0,1000)
   assert (id,day) not in ticks
   ticks.add((id,day));urls.add(url);uids.add(url.split('/')[-2])
   used.append(r)
  sites.append(dict(id=id,lat=lat,lon=lon,epsg=e,nlcd_forest_pct=a['nlcd_pct'],wc_tree_pct=a['tree_pct'],nearest_trainval_km=float(dist_km),paired_seasons=len(count),cloud_dates=len(a['rows']),images=len(q_dates),**a['clear']))
 # Independent inventory of S3 sizes/ETags, including unused incomplete chips.
 inventory={}
 for page in s.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=prefix+'chips/'):
  for obj in page.get('Contents',[]):inventory[obj['Key'][len(prefix):]]=(obj['Size'],obj['ETag'])
 assert all(inventory[r['relative_key']]==(int(r['bytes']),r['etag']) for r in used)
 assert len(used)==len(ticks)==4*len(sites)+len(cloud)
 stats=dict(sites=len(sites),observations=len(used),clear=4*len(sites),cloud=len(cloud),four_paired_seasons=sum(d['paired_seasons']==4 for d in sites),unique_s2_granules=len(uids),tiles=len(set(id.split('_')[1] for id in keep)),degree_groups=len(set(tuple(a['group']) for a in keep.values())),paired_by_season=collections.Counter(q['season'] for q in cloud),bytes=sum(int(r['bytes']) for r in used),overlap_excluded=len(exclude),target_met=len(sites)>=1000 and len(used)>=10000,utc=time.strftime('%FT%TZ',time.gmtime()))
 refs=[]
 for name,b in [('sites.csv',table(sites,list(sites[0]))),('pairs.csv',table(cloud,list(cloud[0]))),('receipts.csv',table(used,list(used[0]))),('plan.json.gz',gzip.compress(dump(keep),compresslevel=2,mtime=0)),('overlaps.json',dump(exclude)),('qa.py',Path(__file__).read_bytes())]:
  refs.append(put(release+'/'+name,b))
 r=put(release+'/summary.json',dump(dict(**stats,artifacts=refs,source_summary=summary)))
 atomic(R/(release+'.json'),dump(dict(**stats,receipt=r)))
 print(stats,r,flush=True)
if __name__=='__main__':audit(sys.argv[1],sys.argv[2])
