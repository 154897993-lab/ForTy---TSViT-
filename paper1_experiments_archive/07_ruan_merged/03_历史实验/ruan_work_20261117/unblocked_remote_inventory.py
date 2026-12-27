from pathlib import Path
import json,os,hashlib,subprocess,platform
BASE=Path('/root/autodl-tmp/paper1_forty_unet')
spec=json.loads(SPEC)
required=spec['historical_required_source_hashes'];matches=[];inspected=0
for parent,dirs,files in os.walk(BASE):
 dirs[:]=[d for d in dirs if d not in {'.git','prepared','predictions','masks','raw','__pycache__','01_source_records','full'}]
 if 'train.py' not in files:continue
 root=Path(parent);p=root/'train.py';inspected+=1
 if hashlib.sha256(p.read_bytes()).hexdigest()!=spec['historical_train_py_sha256']:continue
 checks={name:dict(exists=(root/name).is_file(),match=(root/name).is_file() and hashlib.sha256((root/name).read_bytes()).hexdigest()==digest) for name,digest in required.items()}
 matches.append(dict(root=str(root),all_required_source_files_match=all(v['match'] for v in checks.values()),checks=checks))
env=dict(python=platform.python_version(),platform=platform.platform())
try:
 import torch
 env.update(torch=torch.__version__,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())
 if torch.cuda.is_available():env['GPU']=torch.cuda.get_device_name(0)
except Exception as e:env['torch_error']=repr(e)
print(json.dumps(dict(historical_train_files_inspected=inspected,candidate_source_roots=matches,
 current_environment=env,D_control_launched=False),ensure_ascii=False))
