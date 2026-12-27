from eu_cloud import *
import eu_cloud as ec
from pathlib import Path
import signal,collections,zipfile
oldhost='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'
def lookupwin(r,path):
 f=cache/(r['id']+'_'+path.split('/')[-2]+'.z')
 if f.exists():return np.frombuffer(zlib.decompress(f.read_bytes()),dtype='uint8').reshape(264,264)
 return window(r,path)
ec.window=lookupwin
def both():
 rows=records('combined.csv')
 used={(r['id'],r['season']) for r in rows}
 with open('legacy/pairs.csv') as f:
  for r in csv.DictReader(f):
   if (r['id'],r['season']) not in used and (r.get('cloud_scl') or '').endswith('SCL.tif'):
    r.update(mode='legacy',original_date='');rows.append(r)
 return rows
def k(r,t):return 'chips/'+r['id']+'/'+r[t]+'.npz'
def makecsv(rows):
 b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return b.getvalue().encode()
def report(rows,done,finished):
 good=[r for r in rows if k(r,'clear') in done and k(r,'cloud') in done]
 def count(a):
  dd={(x['id'],x[t]):t for x in a for t in ['clear','cloud']}
  return dict(sites=len({x['id'] for x in a}),pairs=len(a),clear=list(dd.values()).count('clear'),cloud=list(dd.values()).count('cloud'),images=len(dd),modes=dict(collections.Counter(x['mode'] for x in a)))
 if not good:return
 m=json.loads((base/'counts.json').read_text())
 status=dict(utc=time.ctime(),completed=finished,screened=m['screened'],eligible=m['labels'].get('eligible'),mask_matched=count(rows),s3_paired=count(good),s3_objects=len(done))
 print(json.dumps(status),flush=True)
 Path('state.json').write_text(json.dumps(status,indent=2))
 out=makecsv(good);Path('s3_paired.csv').write_bytes(out)
 for name in ['state.json','s3_paired.csv','receipts.csv','errors.csv','eu_run/full_audit.csv','eu_run/labels.csv','eu_run/alternate.csv','eu_run/progress.csv','legacy/progress.csv','legacy/pairs.csv','eu_run/combined.csv','eu_run/counts.json']:
  put('audit/'+name,Path(name).read_bytes())
 put('audit/all_mask_pairs.csv',makecsv(rows))
 if finished:
  with zipfile.ZipFile('audit.zip','w',zipfile.ZIP_DEFLATED) as z:
   for n in ['state.json','s3_paired.csv','receipts.csv','errors.csv','eu_run/full_audit.csv','eu_run/labels.csv','eu_run/readme.txt','legacy/progress.csv']:z.write(n)
   z.writestr('all_mask_pairs.csv',makecsv(rows))
   for n in Path('.').glob('eu_*.py'):z.write(n)
  print(put('audit/final.zip',Path('audit.zip').read_bytes(),True))
if __name__=='__main__':
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if p.read_bytes().split(b'\0')[:3]==[b'python3',b'-u',b'eu_cloud.py'] and (p.parent/'cwd').resolve()==Path.cwd():os.kill(int(p.parent.name),signal.SIGTERM)
  except OSError:pass
 time.sleep(1)
 done={r[0] for r in csv.reader(open('receipts.csv')) if len(r)==5}
 tries=collections.Counter()
 with open('receipts.csv','a',newline='') as f,open('errors.csv','a',newline='') as g,concurrent.futures.ThreadPoolExecutor(44) as pool:
  w=csv.writer(f);v=csv.writer(g)
  while True:
   ec.labels={r['id']:r for r in records('labels.csv')}
   meta=json.loads((base/'counts.json').read_text())
   rows=both()
   todo={}
   for r in rows:
    for t in ['clear','cloud']:
     path=k(r,t)
     if path not in done and tries[path]<2:todo[path]=dict(id=r['id'],date=r[t],kind=t,scl=r[t+'_scl'])
   final=not todo and meta['finished'] and sum(1 for _ in csv.DictReader(open('legacy/progress.csv')))>=meta['alternate_status'].get('no_alt',0)
   report(rows,done,final)
   if final:break
   if not todo:time.sleep(45);continue
   for j in concurrent.futures.as_completed([pool.submit(obs,r) for r in list(todo.values())[:480]]):
    res=j.result()
    if res[0]=='error':tries['chips/'+res[1]+'/'+res[2]+'.npz']+=1;v.writerow(res);g.flush()
    else:w.writerow(res);done.add(res[0]);f.flush()
