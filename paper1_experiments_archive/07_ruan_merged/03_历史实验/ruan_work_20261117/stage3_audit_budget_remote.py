from pathlib import Path
import json,numpy as np,sys
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/task03_real_interface')
data={g:[json.loads(x) for x in (p/'training_runs'/g/'cloud_audit.jsonl').read_text().splitlines()] for g in ['G','B_mul']}
data={g:[r.get('provider',r) for r in records] for g,records in data.items()}
matched=True;coverage_errors={g:[] for g in data};applied=0;samples=0
if len(data['G'])!=len(data['B_mul']):raise ValueError('Different audit batch counts')
for a,b in zip(data['G'],data['B_mul']):
 for key in ['applied','seasons_per_sample','coverage_target_per_sample']:
  if a[key]!=b[key]:matched=False
 applied+=sum(a['applied']);samples+=len(a['applied'])
 for g,r in [('G',a),('B_mul',b)]:
  for used,tgt,actual in zip(r['applied'],r['coverage_target_per_sample'],r['coverage_per_sample_season']):
   if used:coverage_errors[g].extend(abs(float(x)-float(tgt)) for x in actual)
result={'samples_per_group':samples,'applied_samples':applied,'target_probability_seasons_coverage_draws_exactly_matched':matched,
        'actual_coverage_target_absolute_errors':{g:{'count':len(v),'max':max(v),'mean':float(np.mean(v)),'over_0_02':sum(x>0.02 for x in v)} for g,v in coverage_errors.items()},
        'scope':'one-epoch interface training audit; not final G acceptance'}
(p/'matched_budget_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
