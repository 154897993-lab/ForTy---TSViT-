from pathlib import Path
import json
T=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
R=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1')
out={'status':json.loads((T/'evaluation_job_status.json').read_text()) if (T/'evaluation_job_status.json').exists() else None,'runs':[]}
for p in sorted((R/'main_four_scenes').glob('*_seed*')):
 out['runs'].append({'run':p.name,'predictions':sum(1 for x in (p/'predictions').glob('*.npz')),'metrics_ready':(p/'metrics.json').exists()})
out['log_tail']='\n'.join((T/'evaluation_job.log').read_text().splitlines()[-15:])
print(json.dumps(out,ensure_ascii=False))
