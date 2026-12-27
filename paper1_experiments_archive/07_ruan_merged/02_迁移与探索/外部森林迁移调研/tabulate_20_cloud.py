import json,zipfile,csv,io
from pathlib import Path
p=Path('winter_spring_ablation/results.zip')
with zipfile.ZipFile(p) as z:
 manifest=json.loads(z.read('provenance.json'))
 assert len(manifest)==20 and '0006336' not in manifest
 names=list(json.loads(z.read('weights.json')))
 raw=list(csv.DictReader(io.StringIO(z.read('per_site_seed.csv').decode())))
 base={(r['site'],r['model']):float(r['f1_pct']) for r in raw if r['scenario']=='baseline'}
assert names==['A13','CACstar13','DualSup13','A14','CACstar14','DualSup14','A15','CACstar15','DualSup15'],names
keys=('clear','cloudy','covered')
macro={k:[[] for _ in names] for k in keys}
pooled={k:[[0,0,0] for _ in names] for k in keys}
pairs=0
sources={'original':Path('zero_v1'),'expanded_aws':Path('four_season_expansion/held_out/zero_v1')}
plans={key:json.loads((folder/'plan.json').read_text()) for key,folder in sources.items()}
for sid,site in manifest.items():
 cohort=site['cohort']
 data=json.loads((sources[cohort]/(sid+'.json')).read_text())
 plan=plans[cohort][sid]
 assert plan['clear']==site['clear']
 pairs+=len(plan['rows'])
 for k in keys:
  for i,(tp,fp,fn,n) in enumerate(data['metrics'][k]):
   assert 2*tp+fp+fn>0
   score=200*tp/(2*tp+fp+fn)
   if k=='clear':
    assert abs(score-base[sid,names[i]])<0.1
    score=base[sid,names[i]]
   macro[k][i].append(score)
   for j,v in enumerate((tp,fp,fn)):pooled[k][i][j]+=v
print('sites',len(manifest),'pairs',pairs)
for label, scores in [('macro',{k:[sum(x)/len(x) for x in arr] for k,arr in macro.items()}),('pooled',{k:[200*t/(2*t+p+n) for t,p,n in arr] for k,arr in pooled.items()})]:
 for k, vals in scores.items():
  means=[sum(vals[i] for i,m in enumerate(names) if m[:-2]==method)/3 for method in ('A','DualSup','CACstar')]
  print(label,k,means,[x-means[0] for x in means])
