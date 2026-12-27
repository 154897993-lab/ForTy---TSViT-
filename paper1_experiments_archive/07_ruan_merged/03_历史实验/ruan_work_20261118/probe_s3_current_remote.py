from pathlib import Path
import json,hashlib,subprocess,socket
R=Path('/root/autodl-tmp/paper1_forty_unet');T=R/'contracts/P2_formal_eval_20261118_v2'
out={'hostname':socket.gethostname(),'contracts':[],'gpus':subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout,'p2_roots':[],'evaluation_state':{}}
for p in T.glob('*.json'):
 if p.name in ['P2_eval_contract_FROZEN_20261118_v2.json','P2_derived_contract_FROZEN_20261118_v1.json','evaluation_plan.json','delivery_receipt.json']:out['contracts'].append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
for p in R.glob('results/P2*'):out['p2_roots'].append(str(p))
for n in ['evaluation_job_status.json','derived_job_status.json']:
 if (T/n).exists():out['evaluation_state'][n]=json.loads((T/n).read_text())
print(json.dumps(out,ensure_ascii=False))
