from us_build import *
from us_more import expanded
def retain(d):
 id=d['id']; valid={}
 for day,(u,kind) in inputs(d).items():
  f=R/'obs'/f'{id}_{day}.json'
  if f.exists():
   ob=read(f)
   assert ob['scl']==u and ob['kind']==kind
   valid[day]=ob
  elif kind=='clear':return
 rows=[p for p in d['rows'] if p['cloud'] in valid]
 if rows:
  obj=dict(d,obs=valid,rows=rows)
  assert set(inputs(obj))==set(valid)
  atomic(R/'sites'/(id+'.json'),dump(obj))
def run():
 put('protocol/us_resume.py',Path(__file__).read_bytes())
 order=expanded()
 done=set()
 for turn in range(2):
  done.clear()
  while True:
   ready=[f for f in sorted((R/'tiles').glob('*.json')) if f.stem not in done]
   if not ready:
    if (R/'scanned.json').exists():break
    time.sleep(4);continue
   for f in ready:
    a=read(f);t=f.stem;done.add(t)
    sites=[d for d in a['sites'] if not (R/'sites'/(d['id']+'.json')).exists()]
    if not sites:continue
    print(time.ctime(),'tile',t,len(sites),flush=True)
    pending=[]
    for d in sites:
     if not turn and all((R/'obs'/f"{d['id']}_{day}.json").exists() or (R/'issues'/f"{d['id']}_{day}.txt").exists() for day in inputs(d)):
      retain(d)
     elif not turn or any(not (R/'obs'/f"{d['id']}_{day}.json").exists() and 'AssertionError' not in ((R/'issues'/f"{d['id']}_{day}.txt").read_text() if (R/'issues'/f"{d['id']}_{day}.txt").exists() else '') for day in inputs(d)):
      pending.append(d)
    for start in range(0,len(pending),12):
     chunk=pending[start:start+12]
     batch(a,chunk)
     for d in chunk:retain(d)
    if any((R/'sites').glob('*.json')) and (pending or not turn):snapshot()
 snapshot(True)
if __name__=='__main__':run()
