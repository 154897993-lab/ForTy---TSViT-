import collections,csv,datetime,hashlib,json,math
from pathlib import Path
SEEDS=(13,14,15)
METHODS=('A','DualSup','CACstar')
for name in ('zero_v1','single_v1'):
 folder=Path(name)
 plan=json.loads((folder/'plan.json').read_text())
 weights=json.loads((folder/'weights.json').read_text())
 original=list(weights)
 assert set(weights)=={f'{m}{s}' for m in METHODS for s in SEEDS}
 assert all(item[2]==20261100+int(model[-2:]) for model,item in weights.items())
 assert len({item[1] for item in weights.values()})==9
 cs=collections.Counter()
 pairs=set()
 for site,s in plan.items():
  cs['blocks',s['group']]+=1
  if name=='zero_v1':assert len(s['clear'])==4
  for r in s['rows']:
   assert r['id']==site
   a,b=[datetime.date.fromisoformat(r[key]) for key in ('clear','cloud')]
   assert abs((a-b).days)==int(r['gap'])<=30
   assert a.month%12//3==b.month%12//3
   assert 10<=float(r['cloud_pct'])<=75
   assert min(int(r[key]) for key in ('forest_cells20','nonforest_cells20'))>=100
   assert (site,a,b) not in pairs
   pairs.add((site,a,b))
 by_metric=collections.defaultdict(lambda:collections.Counter())
 for site in plan:
  record=json.loads((folder/(site+'.json')).read_text())
  for k,array in record['metrics'].items():
   assert len(array)==9
   assert len({row[3] for row in array})==1
   assert len({row[0]+row[2] for row in array})==1
   for model,row in zip(original,array):
    by_metric[k][model,'tp']+=row[0]
    by_metric[k][model,'fp']+=row[1]
    by_metric[k][model,'fn']+=row[2]
    by_metric[k][model,'pixels']+=row[3]
 scores={}
 for row in csv.DictReader((folder/'by_seed.csv').open()):
  k,m=row['slice'],row['model']
  for col in ('tp','fp','fn','pixels'):assert int(row[col])==by_metric[k][m,col]
  if not row['F1']:continue
  t,p,n=[int(row[col]) for col in ('tp','fp','fn')]
  if 2*t+p+n:assert math.isclose(float(row['F1']),200*t/(2*t+p+n),abs_tol=1e-10)
  if k in ('clear','cloudy','covered','reference'):scores.setdefault(k,{})[m]=round(float(row['F1']),3)
 print(name,len(plan),len(cs),len(pairs),json.dumps(scores,sort_keys=True))
 print('RECOMPUTED',hashlib.sha256((folder/'results.zip').read_bytes()).hexdigest())
