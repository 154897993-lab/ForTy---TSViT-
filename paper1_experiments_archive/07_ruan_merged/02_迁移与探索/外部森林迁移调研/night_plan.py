"""Deterministic selection before inference. Never use model scores."""
import numpy as np,json,gzip,sys,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
N=Path('night');plans=N/'plans';plans.mkdir(exist_ok=True)
test=sorted(json.load(gzip.open('six_meta.gz','rt'))[0])
extra=json.load(open('night_split.json'))
seen=defaultdict(set)
for r in json.load(open('formal_manifest.json'))['records']:seen[r['roi']].add(r['date'])
assert not set(extra)&(set(test)|set(seen))
def src(r):return (N if r in extra else Path('six'))/(r+'.npz')
def group(r):return 'extra_'+extra[r] if r in extra else ('test_seen' if r in seen else 'test_other')
def plan(r):
 file=plans/(r+'.json')
 if file.exists():return
 result=dict(roi=r,domain=r.split('_')[0],group=group(r),obs=[],base=[],multi=[],status='ok')
 def finish(status):
  result['status']=status
  tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(file)
 if not src(r).exists():return finish('missing')
 with np.load(src(r)) as f:y,x,c,s,dates=[f[k] for k in ('y','x','c','s','dates')]
 v=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
 area=v.sum((1,2));n=int((y>=0).sum())
 if not n:return finish('no_label')
 frac=((c>=60)&v).sum((1,2))/area.clip(1)
 clear=((c==0)&v).sum((1,2))
 seasons=[int(d[4:6])%12//3 for d in dates]
 days=[datetime.strptime(d,'%Y%m%d').toordinal() for d in dates]
 eligible=[int(i) for i in np.flatnonzero(area>=.65*n)]
 def bins(i):return int(np.searchsorted([.05,.2,.4,.6,.8],frac[i],side='right'))
 bucket=defaultdict(list); byseason=[[] for _ in range(4)]
 for i in eligible:
  bucket[bins(i),seasons[i]].append(i)
  if bins(i)==0:byseason[seasons[i]].append(i)
 for k,ids in enumerate(byseason):
  result['base'].append(min(ids,key=lambda j:(-clear[j],frac[j],j)) if ids else None)
 def ref(i):
  return min((j for j in byseason[seasons[i]] if abs(days[i]-days[j])<=30),key=lambda j:(abs(days[i]-days[j]),-clear[j],j),default=None)
 def order(i):return (ref(i) is None,dates[i] in seen[r],hashlib.sha256((r+dates[i]).encode()).hexdigest())
 for ids in bucket.values():ids.sort(key=order)
 rng=np.random.default_rng(int(hashlib.sha256(r.encode()).hexdigest()[:8],16))
 while any(bucket.values()) and len(result['obs'])<39:
  keys=sorted(bucket);rng.shuffle(keys)
  for k in keys:
   if not bucket[k]:continue
   i=bucket[k].pop(0)
   result['obs'].append([i,str(dates[i]),seasons[i],bins(i),float(frac[i]),ref(i),str(dates[i]) in seen[r]])
   if len(result['obs'])==39:break
 for k in range(4):
  pairs=[(i,ref(i)) for i in eligible if seasons[i]==k and bins(i)>0 and ref(i)!=None]
  if not pairs:result['multi'].append(None);continue
  i,j=min(pairs,key=lambda p:(-min(frac[p[0]],.8),abs(days[p[0]]-days[p[1]]),-clear[p[1]],p[0]))
  result['multi'].append([i,j,str(dates[i]),str(dates[j])])
 result['base_dates']=[str(dates[i]) if i!=None else None for i in result['base']]
 result['eligible']=len(eligible)
 finish('ok' if eligible else 'no_valid_dates')
if __name__=='__main__':
 for r in test+sorted(extra):
  if src(r).exists():plan(r)
 files=[json.loads(f.read_text()) for f in plans.glob('*.json')]
 for g in sorted(set(x['group'] for x in files)):
  a=[x for x in files if x['group']==g]
  print(g,len(a),sum(len(x['obs']) for x in a),sum(all(x['multi']) for x in a),Counter(x['status'] for x in a))
