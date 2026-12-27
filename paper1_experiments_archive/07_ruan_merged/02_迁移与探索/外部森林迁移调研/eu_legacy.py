import eu_catalog as ec
from eu_report import *
import eu_match as em,eu_cloud as cloud,eu_alt as alt
from eu_cloud import put
import json
oldhost='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'
ec.host=em.host=alt.host=cloud.host=oldhost
old=Path('legacy');old.mkdir(exist_ok=True);em.base=alt.base=old
def listing(task):
 tile,m=task;p=old/f'{tile}_{m}.txt'
 if p.exists():return
 prefix=f'sentinel-s2-l2a-cogs/{int(tile[1:3])}/{tile[3]}/{tile[4:]}/2018/{m}/'
 xml=ec.get(oldhost+'?list-type=2&prefix='+prefix+'&delimiter=/').decode()
 assert '<IsTruncated>false' in xml
 p.write_text(''.join(s+'SCL.tif\n' for s in re.findall(r'<Prefix>([^<]+_L2A/)</Prefix>',xml)))
def test(t):
 r,k=t
 try:
  row,pairs=em.one(t)
  if row[4] in ('not_clear','missing_date'):row,pairs=alt.alternative(t)
  return row,pairs
 except Exception as e:return [r['id'],k,key(r,k),'','error',str(e)[:150]],[]
if __name__=='__main__':
 for src,dst in [('progress.csv','progress.csv'),('verified.csv','pairs.csv')]:
  if not (old/dst).exists():(old/dst).write_text((base/src).read_text().splitlines()[0]+'\n')
 done={(r['id'],r['season']) for r in csv.DictReader(open(old/'progress.csv'))}
 with concurrent.futures.ThreadPoolExecutor(22) as pool,open(old/'progress.csv','a',newline='') as a,open(old/'pairs.csv','a',newline='') as b:
  w=csv.writer(a);v=csv.writer(b)
  while True:
   meta=json.loads((base/'counts.json').read_text())
   labels={r['id']:dict(lookup[r['id']],**r) for r in read('labels.csv') if r.get('status')=='ok'}
   tasks=[(labels[r['id']],r['season']) for r in read('alternate.csv') if r.get('status')=='no_alt' and (r['id'],r['season']) not in done]
   tasks.sort(key=lambda t:seasons.index(t[1]))
   if not tasks:
    if meta['finished']:break
    time.sleep(45);continue
   jobs=tasks[:320]
   list(pool.map(listing,set((key(r,k),m) for r,k in jobs for m in months[k])))
   for j in concurrent.futures.as_completed([pool.submit(test,t) for t in jobs]):
    row,pairs=j.result();done.add(tuple(row[:2]));v.writerows(pairs);b.flush();w.writerow(row);a.flush()
   for name in ('progress.csv','pairs.csv'):put('legacy/'+name,(old/name).read_bytes())
   print(time.ctime(),len(done),sum(1 for _ in open(old/'pairs.csv'))-1,flush=True)
