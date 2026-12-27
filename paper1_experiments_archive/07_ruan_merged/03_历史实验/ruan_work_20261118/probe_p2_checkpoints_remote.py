from pathlib import Path
import json,hashlib,torch,subprocess
R=Path('/root/autodl-tmp/paper1_forty_unet')
out={'runs':[],'gpu':subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout,'files':{}}
for root in R.glob('results/P2*'):
 if not root.is_dir():continue
 for run in root.iterdir():
  if not run.is_dir():continue
  h=run/'history.json'
  history=json.loads(h.read_text()) if h.exists() else []
  item={'directory':str(run),'history_epochs':len(history),'last_logged_epoch':history[-1].get('epoch') if history else None,'files':[p.name for p in run.iterdir() if p.is_file()]}
  for name in ['best.pt','last.pt']:
   p=run/name
   if p.exists():
    b=p.read_bytes();s=torch.load(p,map_location='cpu',weights_only=True)
    item[name]={'sha256':hashlib.sha256(b).hexdigest(),'epoch':s['epoch'],'group':s.get('group'),'seed':s.get('seed'),'provenance':s['provenance'],'model_config':s['model_config'],'saved_keys':list(s)}
  out['runs'].append(item)
for p in [R/'ruan_delivery_20261117/p2_assets_atomic10_review_20261118_v1/code/accepted_evaluator/contracts_v2.py',R/'ruan_delivery_20261117/p2_assets_atomic10_review_20261118_v1/code/accepted_evaluator/evaluate_v2.py']:
 out['files'][str(p)]=p.read_text()
print(json.dumps(out,ensure_ascii=False))
