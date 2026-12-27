import json,pathlib,statistics as st,collections
from pathlib import Path
ps=json.load(open('strict_main_final/plan.json'))
g={r[0]:r[2] for r in map(json.loads,open('strict_main_gcs/progress.jsonl')) if r[1]=='ok' and Path('strict_main_with_gcs/'+r[0]+'.json').exists()}
g={k:v for k,v in g.items() if k not in json.load(open('todo467.json')) or k in ['0028922','0029283']}
sites={**ps,**g}
assert len(sites)==224
print(len(sites),sum(len(r['rows']) for r in sites.values()),sum(len(r['inputs']) for r in sites.values()),len(set(r['group'] for r in sites.values())),collections.Counter(len(set(a['season'] for a in r['rows'])) for r in sites.values()))
M=[json.loads((Path('strict_main_final' if k in ps else 'strict_main_with_gcs')/(k+'.json')).read_bytes())['metrics'] for k in sites]
order=list(json.load(open('zero_v1/weights.json')))
print(order)
def score(t,p,n,v):return 200*t/(2*t+p+n)
for typ in ['A','DualSup','CACstar']:
 rows=[]
 for seed in ('13','14','15'):
  def cm(label,method=typ):
   i=order.index(method+seed)
   return [sum(m[label][i][j] for m in M) for j in range(4)]
  def sub(a,b):return [x-y for x,y in zip(a,b)]
  def plus(a,b):return [x+y for x,y in zip(a,b)]
  z=[score(*cm(k)) for k in ['clear','paired_clear_all','cloudy','covered','reference','sunlit']]
  z.extend([score(*plus(sub(cm('cloudy','A'),cm('covered','A')),cm('covered'))),score(*plus(sub(cm('cloudy'),cm('covered')),cm('covered','A')))])
  rows.append(z)
 print(typ,[round(st.mean(v),4) for v in zip(*rows)])
 for j in range(4):
  vv=[]
  for seed in ('13','14','15'):
   name='bin'+str(j)+'_'
   def subset(label,method):
    i=order.index(method+seed)
    return [sum(m[name+label][i][k] for m in M if name+label in m) for k in range(4)]
   vv.append([score(*subset('all',typ)),score(*subset('covered',typ)),score(*plus(sub(subset('all','A'),subset('covered','A')),subset('covered',typ)))])
  print(j,sum('bin'+str(j)+'_all' in m for m in M),[round(st.mean(v),3) for v in zip(*vv)])
import json,pathlib,statistics as st,collections
from pathlib import Path
ps=json.load(open('strict_main_final/plan.json'))
g={r[0]:r[2] for r in map(json.loads,open('strict_main_gcs/progress.jsonl')) if r[1]=='ok' and Path('strict_main_with_gcs/'+r[0]+'.json').exists()}
g={k:v for k,v in g.items() if k not in json.load(open('todo467.json')) or k in ['0028922','0029283']}
sites={**ps,**g}
assert len(sites)==224
print(len(sites),sum(len(r['rows']) for r in sites.values()),sum(len(r['inputs']) for r in sites.values()),len(set(r['group'] for r in sites.values())),collections.Counter(len(set(a['season'] for a in r['rows'])) for r in sites.values()))
M=[json.loads((Path('strict_main_final' if k in ps else 'strict_main_with_gcs')/(k+'.json')).read_bytes())['metrics'] for k in sites]
order=list(json.load(open('zero_v1/weights.json')))
print(order)
def score(t,p,n,v):return 200*t/(2*t+p+n)

import numpy as np
G=sorted(set(v['group'] for v in sites.values()))
D=np.zeros((len(G),4,9,4))
for v,m in zip(sites.values(),M):
 for j,c in enumerate(['clear','cloudy','covered','reference']):D[G.index(v['group']),j]+=m[c]
rng=np.random.default_rng(13)
def f(m):
 t,p,n,v=np.moveaxis(m,-1,0);return (200*t/(2*t+p+n)).mean(-1)
results=[]
for i in range(50):
 w=rng.multinomial(len(G),[1/len(G)]*len(G),size=100)
 r=(w@D.reshape(len(G),-1)).reshape(100,4,9,4)
 a,b,c,d=[x[:,::3] for x in np.moveaxis(r,1,0)]
 vals=[]
 for stp in [2,1]:
  A,B,C,R=[x[:,stp::3] for x in np.moveaxis(r,1,0)]
  vals.extend([f(A)-f(a),f(B)-f(b),f(C)-f(c),f(C)-f(c)-f(R)+f(d),f(b-c+C)-f(B)])
 vals.extend([f(r[:,i,1::3])-f(r[:,i,2::3]) for i in range(3)])
 results.extend(np.stack(vals,axis=1))
print(np.percentile(results,[2.5,97.5],axis=0).T.round(3))

