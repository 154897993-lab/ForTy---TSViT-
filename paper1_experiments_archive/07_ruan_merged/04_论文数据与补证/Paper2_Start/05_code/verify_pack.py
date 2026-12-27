import hashlib,csv,itertools,statistics,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
 h,name=line.split('  ',1)
 assert sha(root/name)==h,name
def rows(name):return list(csv.DictReader((root/'02_US'/name).open(encoding='utf-8-sig')))
def key(r):return (r['cohort'],r['slice'],r['method'])
means={}
for r in rows('by_seed.csv'):
 t,p,n=map(int,(r['tp'],r['fp'],r['fn']))
 v=200*t/(2*t+p+n)
 assert abs(v-float(r['F1_pct']))<1e-9
 means.setdefault(key(r),{})[r['seed']]=v
assert len(means)==128 and all(set(a)=={'13','14','15'} for a in means.values())
m={k:statistics.mean(v.values()) for k,v in means.items()}
for r in rows('metrics.csv'):assert abs(m[key(r)]-float(r['forest_F1_pct']))<1e-9
for r in rows('contrasts.csv'):
 if '_minus_' in r['contrast']:
  a,b=r['contrast'].split('_minus_')
  assert abs(m[r['cohort'],r['slice'],a]-m[r['cohort'],r['slice'],b]-float(r['delta_pp']))<1e-9
for r in rows('artifact_receipts.csv'):
 name=r['relative_key'].split('/')[-1]
 p=root/'02_US'/name
 if name in ('evaluate_idea.py','evaluate.py','previous_factor03b.py'):
  p=root/'05_code'/dict(zip(('evaluate_idea.py','evaluate.py','previous_factor03b.py'),('us_fusion_route.py','us_eval.py','factor03b.py')))[name]
 if p.exists():assert sha(p)==r['sha256'],name
import tempfile,shutil
with tempfile.TemporaryDirectory() as td:
 d=Path(td);(d/'05_code').mkdir();(d/'02_US').mkdir()
 shutil.copy(root/'02_US/by_seed.csv',d/'02_US')
 shutil.copy(root/'05_code/recompute.py',d/'05_code')
 subprocess.run([sys.executable,str(d/'05_code/recompute.py')],check=True)
 assert sha(d/'05_code/recomputed.csv')==sha(root/'02_US/森林占比与误差复算.csv')
states=list(itertools.product('01',repeat=4))
edges=[(''.join(s),i,''.join(s[:i]+('0',)+s[i+1:])) for s in states for i,v in enumerate(s) if v=='1' and s.count('1')>=2]
assert len(edges)==28 and len(set(t[0] for t in edges))==11
assert list(csv.reader((root/'03_选题与预实验/组合表.csv').open(encoding='utf-8-sig')))[1:]==[[a,('DJF','MAM','JJA','SON')[i],b] for a,i,b in edges]
print('OK - SHA256, F1 128/384, paired contrasts, coverage table, 16 states/28 swaps')

