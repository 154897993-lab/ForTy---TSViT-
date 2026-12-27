"""Recheck Figs. 6, S7, S9 and S10 against the archived French confusion counts."""
from pathlib import Path
import csv,gzip,numpy as np
from collections import defaultdict
D=Path(__file__).resolve().parents[1]/'data'
def read(n):
 with (D/(n+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def eq(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
def f1(x):
 tp,fp,fn,n=np.moveaxis(x,-1,0)
 return 200*tp/(2*tp+fp+fn)
def avg(x):return f1(x.sum(0)).mean(-1)
M=['A','DualSup','CACstar']
A=defaultdict(lambda:np.zeros((520,3,3,4),np.int64));seen=set()
with gzip.open(D/'FR_grouped_counts.csv.gz','rt',encoding='utf8')as f:
 for r in csv.DictReader(f):
  key=(r['experiment'],int(r['variant']) if r['variant'].isdigit()else r['variant'],r['region'])
  ij=(int(r['roi']),M.index(r['method']),int(r['seed'])-13)
  assert (key,ij) not in seen
  seen.add((key,ij))
  A[key][ij]=[int(r[k])for k in ('tp','fp','fn','pixels')]
for x in A.values():
 assert (x>=0).all() and (x[...,:3].sum(-1)<=x[...,3]).all()
 for y in (x[...,3],x[...,0]+x[...,2]):assert (y==y[:,:1,:1]).all()
def support(x):
 n=x[:,0,0,3]
 return np.count_nonzero(n),n.sum()
for r in read('T3_FR_hits'):
 k=int(r['n_cloudy']);m=M.index(r['method']);v=r['hits']
 x=A['multi',k,v];y=A['anchor',k,v]
 assert support(x)==(int(r['ROIs']),int(r['pixels']))
 assert np.array_equal(x[...,3],y[...,3]) and np.array_equal(x[...,0]+x[...,2],y[...,0]+y[...,2])
 eq([avg(x)[m],avg(y)[m]],[float(r['cloudy_F1']),float(r['clear_F1'])])
for k in range(5):
 x=A['multi',k,'all'];combs=[j for j in range(16) if j.bit_count()==k]
 assert support(x)==(420,len(combs)*2080204)
 assert np.array_equal(sum(A['multi_combo',j,'all'] for j in combs),x)
 if k:
  for w in ['multi','anchor']:
   once=A[w,k,'once'];rep=A[w,k,'repeat'] if k>1 else 0
   assert np.array_equal(once+rep,A[w,k,'any'])
  assert np.array_equal(A['multi',k,'any']+A['multi',k,'none'],x)
for r in read('T3_FR_combinations'):
 k=int(r['code']);eq(avg(A['multi_combo',k,'all']),[float(r[m]) for m in M])
for r in read('T3_FR_levels'):eq(avg(A['multi',int(r['n_cloudy']),'all'])[M.index(r['method'])],float(r['F1']))
# Reproduce the fixed-seed, paired ROI resampling used for the primary estimates.
for view,scene,area in [('clear','sunny','clear'),('cloudy','cloudy','all'),('covered','cloudy','cloud')]:
 x=A['overall',scene,area];assert support(x)[0]==520
 score=f1(x.sum(0))
 rng=np.random.default_rng(13)
 w=rng.multinomial(520,np.full(520,1/520),size=5000)
 z=f1((w@x.reshape(520,-1).astype(float)).reshape(5000,3,3,4)).mean(-1)
 for i,m in enumerate(M):
  r,=[u for u in read('T1_scores')if (u['cohort'],u['method'],u['view'])==('FR520',m,view)]
  eq([score[i].mean(),score[i].std(ddof=1)],[float(r['F1']),float(r['seed_SD'])])
  eq(np.percentile(z[:,i]-z[:,0],[2.5,97.5]),[float(r['lo95']),float(r['hi95'])])
print('PASS',len(seen),'rows; F1 and 5000 ROI bootstrap for France, 16 combinations, all single/repeated cloud flags and anchors.')

