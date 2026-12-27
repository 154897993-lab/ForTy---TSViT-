from pathlib import Path
import subprocess,json
R=Path('/root/autodl-tmp/paper1_forty_unet')
files=[]
for p in R.rglob('*'):
 if not p.is_file() or p.suffix not in ['.csv','.json','.parquet']:continue
 if any(t in str(p) for t in ['/predictions/','/receipts/','/masks/']):continue
 if any(t in p.name.lower() for t in ['stats','population','batch','benchmark','comparison','history','manifest']):files.append({'path':str(p),'bytes':p.stat().st_size})
print(json.dumps({'gpu':subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout,'python_processes':subprocess.run(['pgrep','-af','python.*(train|run_experiments|fit_train)'],capture_output=True,text=True).stdout,'candidate_evidence':files},ensure_ascii=False))
