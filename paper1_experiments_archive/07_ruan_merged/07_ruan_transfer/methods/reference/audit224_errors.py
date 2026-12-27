"""Read-only. Run with Python 3 + NumPy from the EU18 evaluation root.
This is an exploratory 224-site snapshot, not a moving final cohort.
"""
import json, collections, hashlib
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


import numpy as np
assert order==[name+str(seed) for seed in [13,14,15] for name in ['A','CACstar','DualSup']]
G=sorted(set(v['group'] for v in sites.values()))
keys=['clear','cloudy','covered','reference','sunlit','shadow']
D=np.zeros((len(G),6,9,4))
for v,m in zip(sites.values(),M):
 for j,c in enumerate(keys):D[G.index(v['group']),j]+=m.get(c,0)
assert hashlib.sha256('\n'.join(sorted(sites)).encode()).hexdigest()=='25759b588fd0dee57ac0ce97a5c5fae65c30053235d2a0890f2b46c59089d47e'
assert hashlib.sha256(D.astype('<i8').tobytes()).hexdigest()=='2a8f8e4a510d497b791429e31c3d41ddfe98b110ec6d770604c23488c7cc7fee'
def metrics(m):
 t,p,n,v=np.moveaxis(m,-1,0)
 return np.stack([200*t/(2*t+p+n),100*t/(t+p),100*t/(t+n),100*p/(v-t-n)],axis=-1).mean(axis=-2)
def f(m):
 t,p,n,v=np.moveaxis(m,-1,0)
 return (200*t/(2*t+p+n)).mean(axis=-1)
def split(r):
 a,b,c,d,e,h=np.moveaxis(r,-3,0)
 return a,b,c,d,e,h,b-c-e-h
for name,m in zip(keys+['other'],split(D.sum(axis=0))):
 assert (m>=0).all() and np.ptp(m[:,3])==0 and np.ptp(m[:,0]+m[:,2])==0
 print(name,int(m[0,3]),'F1/P/R/FPR A DualSup CAC*',np.stack([metrics(m[i::3]) for i in [0,2,1]]).round(4))
def stats(r):
 a,b,c,d,e,h,o=split(r)
 A=lambda z:z[...,::3,:]
 C=lambda z:z[...,1::3,:]
 hard=A(b-c)+C(c)
 plus=hard-A(h)+C(h)
 sun=C(b-e)+A(e)
 return np.stack([f(hard),f(plus),f(sun),f(hard)-f(C(b)),f(plus)-f(hard),f(sun)-f(hard),f(plus)-f(C(b)),f(sun)-f(C(b)),f(C(h))-f(A(h)),f(C(e))-f(A(e)),f(C(o))-f(A(o)),f(C(c))-f(A(c))-f(C(d))+f(A(d)),*(metrics(C(c))-metrics(A(c))).T],axis=-1)
rng=np.random.default_rng(13)
results=[]
for i in range(50):
 w=rng.multinomial(len(G),[1/len(G)]*len(G),size=100)
 r=(w@D.reshape(len(G),-1)).reshape(100,6,9,4)
 results.extend(stats(r))
for name,row in zip('hard plus sun hard-C plus-hard sun-hard plus-C sun-C shadow sunlit other paired_gap covered_F1 covered_precision covered_recall covered_fpr'.split(),np.vstack([stats(D.sum(axis=0,keepdims=True)),np.percentile(results,[2.5,97.5],axis=0)]).T):print(name,row.round(4))

for j in (0,2,3):
 m=D[:,j].sum(axis=0)
 print(keys[j],'truth %, pred %, per seed F1 %')
 print(np.stack([100*(m[:,0]+m[:,2])/m[:,3],100*(m[:,0]+m[:,1])/m[:,3],200*m[:,0]/(2*m[:,0]+m[:,1]+m[:,2])],axis=-1).round(4))
print('shadow sites', sum('shadow' in m for m in M))
for j in [0,2]:
 m=np.stack([q[keys[j]] for q in M])
 delta=f(m[:,1::3])-f(m[:,::3])
 ok=np.isfinite(delta)
 print(keys[j],'valid, +, -, =, q10/50/90',ok.sum(),(delta>0).sum(),(delta<0).sum(),(delta==0).sum(),np.percentile(delta[ok],[10,50,90]))

# Binary quantity and allocation disagreement. Take abs within site before pooling.
def decomp(m):
 t,p,n,v=np.moveaxis(m.astype(float),-1,0)
 return 100*np.stack([t+n,t+p,p+n,abs(p-n),2*np.minimum(p,n),p,n],axis=-1).sum(axis=0)/v.sum(axis=0)[:,None]
for key in ['covered','reference','clear']:
 m=np.stack([q[key] for q in M])
 print(key,'truth pred total_error Q alloc FP/N FN/N')
 for i in [0,2,1]:
  d=decomp(m[:,i::3])
  assert np.allclose(d[:,2],d[:,3]+d[:,4])
  print(order[i][:-2],d.mean(axis=0).round(5),'pooled Q',decomp(m[:,i::3].sum(axis=0,keepdims=True)).mean(axis=0)[3:].round(5))
 if key!='covered':continue
 z=np.zeros((len(G),9,7))
 for row,v in zip(m,sites.values()):
  z[G.index(v['group'])]+=decomp(row[None])*row[0,3]/100
 rng=np.random.default_rng(13)
 diff=[]
 for i in range(50):
  w=rng.multinomial(len(G),[1/len(G)]*len(G),size=100)
  pairs=z[:,1::3,:].mean(axis=1)-z[:,::3,:].mean(axis=1)
  diff.extend(100*(w@pairs)/(w@D[:,2,0,3])[:,None])
 print('CI CAC*-A',np.percentile(diff,[2.5,97.5],axis=0).T.round(4))
