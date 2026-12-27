from eu_legacy import *
from eu_final import both
import eu_cloud as cl
from eu_report import lookup
import hashlib
geo={r['id']:r for r in csv.DictReader(open('eu_geo.csv.ready'))}
cl.prefix+='aux/'
def scan(x):
 r=dict(lookup[x],**labels[x])
 found={}
 for k in ['winter','spring','fall','summer']:
  if k in known[x]:continue
  tile=key(r,k);ref=dt.date.fromisoformat(r[k].split('/')[2][:8])
  if int(tile[1:3])+32600!=int(r['epsg']):return [x,'zone',{}]
  for m in months[k]:listing((tile,m))
  paths=[p for m in months[k] for p in (old/f'{tile}_{m}.txt').read_text().splitlines()]
  for p in sorted(paths,key=lambda p:(abs((date(p)-ref).days),p)):
   if np.isin(em.window(r,p),[4,5,6]).all():
    found[k]=p;break
  if k not in found:return [x,'no_'+k,{}]
 result={}
 for k,p in found.items():
  d=str(date(p));rec=cl.obs(dict(id=x,date=d,kind='clear',scl=oldhost+p))
  if rec[0]=='error':return [x,'bad_band',{},rec]
  result[k]=[d,rec,oldhost+p]
 return [x,'ok',result]
def safe(x):
 try:return scan(x)
 except Exception as e:return [x,'error',{},repr(e)[:160]]
dest=Path('aux.jsonl');dest.touch()
done={json.loads(s)[0] for s in dest.read_text().splitlines() if s}
with dest.open('a') as f,concurrent.futures.ThreadPoolExecutor(20) as pool:
 while True:
  labels={r['id']:r for r in read('labels.csv') if r.get('status')=='ok'};cl.labels=labels
  known=collections.defaultdict(set)
  for r in both():known[r['id']].add(r['season'])
  ids=sorted((x for x in known if x not in done and float(geo[x]['nearest_km_capped_10'])>=4),key=lambda x:(-len(known[x]),x))
  if not ids:
   if json.loads(Path('state.json').read_text())['completed']:break
   time.sleep(45);continue
  for a in pool.map(safe,ids[:100]):
   done.add(a[0]);f.write(json.dumps(a)+'\n');f.flush()
  print(time.ctime(),len(done),collections.Counter(json.loads(q)[1] for q in dest.read_text().splitlines()),flush=True)
  cl.put('progress.jsonl',dest.read_bytes())
