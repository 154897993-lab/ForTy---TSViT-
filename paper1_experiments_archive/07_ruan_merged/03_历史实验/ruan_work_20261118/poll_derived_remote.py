from pathlib import Path
import json,time
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
out={'derived':json.loads((t/'derived_job_status.json').read_text()),'log_tail':'\n'.join((t/'derived_job.log').read_text().splitlines()[-12:]),'processes':[]}
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:
   cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
   if 'evaluate_derived_shared_p2.py' in cmd or 'run_derived_after_main.py' in cmd:out['processes'].append({'pid':p.name,'command':cmd})
  except OSError:pass
r=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1/main_four_scenes')
out['main_metrics']={}
for run in sorted(r.glob('*_seed*')):
 if (run/'metrics.json').exists():
  m=json.loads((run/'metrics.json').read_text());out['main_metrics'][run.name]={s:{k:m['scenes'][s]['whole'][k] for k in ['forest_macro_f1','planted_f1','miou']} for s in ['S0','S1','S2','S3']}
print(json.dumps(out,ensure_ascii=False))
