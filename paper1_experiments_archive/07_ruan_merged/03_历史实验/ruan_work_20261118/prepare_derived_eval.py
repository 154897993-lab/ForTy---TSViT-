from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
data=base64.b64encode((Path(__file__).parent/'evaluate_derived_shared_p2.py').read_bytes()).decode()
code=f'''from pathlib import Path
import json,base64,hashlib,sys
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
p=t/'code/evaluate_derived_shared_p2.py';assert not p.exists();p.write_bytes(base64.b64decode({data!r}))
c=json.loads((t/'P2_eval_contract_FROZEN_20261118_v2.json').read_text());c['evaluator_sources'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
c['derived_evaluation']={{'settings':7,'rows_per_model':7000,'scene_names':['S2','S3'],'driver':str(p),'metrics_and_engine_unchanged':True,'inference_batch':1,'shared_degradation_across_models':True}}
cp=t/'P2_derived_contract_FROZEN_20261118_v1.json';cp.write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\\n',encoding='utf-8')
sys.path.insert(0,str(t/'code'));from contracts_v2 import read_contract
_,h,_=read_contract(cp)
print(json.dumps({{'status':'READY','contract':str(cp),'sha256':h,'driver_sha256':c['evaluator_sources'][p.name]}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),check=False);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
