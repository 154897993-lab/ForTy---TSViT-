from pathlib import Path
import json,sys,time,traceback,os
T=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
sys.path.insert(0,str(T/'code'))
from evaluate_v2 import evaluate
from common import save_json
plan=json.loads((T/'evaluation_plan.json').read_text())
out=Path('/root/autodl-tmp/paper1_forty_unet/results/P2_formal_validation_20261118_v1/main_four_scenes')
try:
 os.nice(10)
 save_json(T/'evaluation_job_status.json',{'status':'RUNNING','pid':os.getpid(),'output':str(out),'started_unix':time.time(),'checkpoint_count':len(plan['ready'])})
 result=evaluate([x['snapshot'] for x in plan['ready']],plan['contract'],out,device='cuda',threads=1)
 save_json(T/'evaluation_job_status.json',{'status':'COMPLETED','result':result})
 print(json.dumps(result,ensure_ascii=False),flush=True)
except BaseException:
 save_json(T/'evaluation_job_status.json',{'status':'FAILED','traceback':traceback.format_exc()})
 raise
