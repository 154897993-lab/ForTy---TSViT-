from us_get import *
from concurrent.futures import as_completed
import csv
fetchers=ThreadPoolExecutor(30)
workers=ThreadPoolExecutor(12)
def save_obs(d,label,day,u,kind):
 id=d['id'];f=R/'obs'/f'{id}_{day}.json'
 if f.exists():
  a=read(f);assert a['scl']==u and a['kind']==kind
  return a
 assert str(dt(u))==day
 futures=[fetchers.submit(part,d,u,b) for b in bands+['SCL']]
 off=offset(u)
 z=[a.result() for a in futures];scl=z.pop()
 dn=np.stack(z)
 assert dn.shape==(10,264,264) and dn.min()>0 and scl.shape==(264,264)
 n,w=label;y=forest(n)
 c=np.stack([y,w==10]).reshape(2,132,2,132,2).sum((2,4))
 a=check(scl[::2,::2],c)
 if kind=='clear':assert a=='clear'
 else:assert a==next(q for q in [dict((k,h[k]) for k in a) for h in d['rows'] if h['cloud']==day])
 buf=io.BytesIO()
 np.savez(buf,dn=dn,bands=bands,scl=scl,forest_type=y.astype('uint8'),nlcd=n,worldcover=w,epsg=d['epsg'],transform=[10,0,d['x'],0,-10,d['y']],source=u,date=day,kind=kind,boa_offset_subtract=off)
 key=f'chips/{id}/{day}.npz'
 receipt=put(key,buf.getvalue())
 out=dict(id=id,date=day,scl=u,kind=kind,offset_subtract=off,receipt=receipt)
 atomic(f,dump(out))
 return out
def inputs(d):
 res={day:(u,'clear') for day,u in d['anchors'].values()}
 for p in d['rows']:
  assert 1<=p['gap']<=30 and season(date.fromisoformat(p['clear']))==p['season']==season(date.fromisoformat(p['cloud']))
  assert d['anchors'][p['season']]==[p['clear'],p['clear_scl']]
  assert p['cloud'] not in res
  res[p['cloud']]=(p['cloud_scl'],'cloud')
 assert len(d['anchors'])==4 and 5<=len(res)<=16 and d['km']>=4
 return res
def batch(a,sites):
 t=a['tile'];r=a['labels']
 raw=s.get_object(Bucket=bucket,Key=prefix+r[0])['Body'].read()
 assert hashlib.sha256(raw).hexdigest()==r[2]
 jobs={};records=collections.defaultdict(dict)
 with np.load(io.BytesIO(raw)) as labels:
  for d in sites:
   id=d['id'];label=labels[id]
   assert label.shape==(2,264,264)
   for day,(u,k) in inputs(d).items():
    jobs[workers.submit(save_obs,d,label,day,u,k)]=(d,day)
 for task in as_completed(jobs):
  d,day=jobs[task];id=d['id']
  try:
   records[id][day]=task.result()
   if len(records[id])==len(inputs(d)):
    obj=dict(**d,obs=records[id])
    atomic(R/'sites'/(id+'.json'),dump(obj))
  except Exception as e:
   print('FAILED',id,day,repr(e)[:240],flush=True)
   atomic(R/'issues'/f'{id}_{day}.txt',traceback.format_exc().encode())
def snapshot(final=False):
 ls=sorted((R/'sites').glob('*.json'))
 plan={};pairs=[];receipts=[];tiles_used=set();groups=set();scenes=set()
 all4=0;byseason=collections.Counter();seen=set()
 for f in ls:
  d=read(f);id=d['id'];assert id==f.stem and id not in plan
  obs=d.pop('obs');assert set(obs)==set(inputs(d))
  d['clear']={k:v[0] for k,v in d.pop('anchors').items()}
  d['inputs']={day:[a['receipt'][0],a['receipt'][2],a['scl']] for day,a in obs.items()}
  d['offset_subtract']={day:a['offset_subtract'] for day,a in obs.items()}
  for a in obs.values():
   k=a['receipt'][0];assert k not in seen;seen.add(k)
   receipts.append(a['receipt']);scenes.add(a['scl'])
  for q in d['rows']:q.update(id=id);byseason[q['season']]+=1
  pairs+=d['rows'];plan[id]=d;tiles_used.add(id.split('_')[1]);groups.add(tuple(d['group']))
  all4+=int(len(set(q['season'] for q in d['rows']))==4)
 counts=dict(sites=len(ls),observations=len(receipts),clear=4*len(ls),cloud=len(pairs),four_cloud_seasons=all4,unique_scene_urls=len(scenes),tiles=len(tiles_used),degree_groups=len(groups),cloud_pairs_by_season=byseason,bytes=sum(x[1] for x in receipts))
 assert counts['observations']==counts['clear']+counts['cloud']
 dest='final' if final else 'progress'
 refs=[]
 def save(name,blob):
  refs.append(put(dest+'/'+name,blob))
 save('plan.json.gz',gzip.compress(dump(plan),compresslevel=1,mtime=0))
 out=io.StringIO();w=csv.writer(out);w.writerow(['relative_key','bytes','sha256','etag','put_request','get_request']);w.writerows(receipts)
 save('receipts.csv',out.getvalue().encode())
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
 save('pairs.csv',out.getvalue().encode())
 if final:
  rejected={f.stem:f.read_text()[-800:] for f in (R/'issues').glob('*.txt') if not (R/'obs'/(f.stem+'.json')).exists()}
  save('unresolved.json',dump(rejected));counts['failed_observations']=len(rejected)
 counts.update(status=dest,updated_utc=time.strftime('%FT%TZ',time.gmtime()),target_met=len(ls)>=1000 and len(receipts)>=10000)
 root=put(dest+'/summary.json',dump(dict(**counts,artifacts=refs)))
 atomic(R/(dest+'.json'),dump(dict(**counts,receipt=root)))
 print(time.ctime(),counts,flush=True)
 return counts
def run():
 assert 'QA_OK' in (R/'check.log').read_text()
 for n in ['us_scan.py','us_full.py','us_get.py','us_build.py']:
  put('protocol/'+n,Path(n).read_bytes())
 tried=collections.Counter()
 while True:
  ready=[t for t in tiles() if (R/'tiles'/(t+'.json')).exists() and tried[t]<1]
  if not ready:
   if not (R/'scanned.json').exists():time.sleep(6);continue
   ready=[t for t in tiles() if (R/'tiles'/(t+'.json')).exists() and tried[t]<2]
   if not ready:break
  for t in ready:
   a=read(R/'tiles'/(t+'.json'));tried[t]+=1
   sites=[d for d in a['sites'] if not (R/'sites'/(d['id']+'.json')).exists()]
   if not sites:continue
   print(time.ctime(),'tile',t,len(sites),flush=True)
   batch(a,sites)
   if any((R/'sites').glob('*.json')):snapshot()
 snapshot(True)
if __name__=='__main__':run()
