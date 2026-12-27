from pathlib import Path
import subprocess,json
K=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115')
remote=r"""from pathlib import Path
import json,hashlib,os,shutil
R=Path('/root/autodl-tmp/paper1_forty_unet')
out={'project_exists':R.is_dir(),'data_disk_free':shutil.disk_usage('/root/autodl-tmp').free}
if R.is_dir():
 out.update(code_dirs=[p.name for p in (R/'code').iterdir()] if (R/'code').exists() else [],last_checkpoints=len(list(R.rglob('last.pt'))),data_dirs=[p.name for p in (R/'data').iterdir()] if (R/'data').exists() else [])
 out['data_counts']={}
 for data in (R/'data').iterdir():
  if (data/'prepared').is_dir():out['data_counts'][data.name]={s:len(list((data/'prepared'/s).glob('*.npz'))) for s in ['train','validation']}
 out['protocols']=[]
 provider_paths=set()
 for n in ['A_b8_e100','B_ind_b8_e100','B_ovl_b8_e100','B_ovl_D_b8_e100']:
  f=R/'results/sweep500_cloud_20261115'/n/'protocol.json'
  if not f.exists():continue
  cfg=json.loads(f.read_text())
  row={'run':n,'data':cfg.get('data'),'clouds':cfg.get('clouds'),'training':cfg.get('training'),'evaluation':cfg.get('evaluation')}
  out['protocols'].append(row)
  provider=cfg.get('clouds',{}).get('provider')
  if provider:
   module=provider.split(':')[0].replace('.','/')+'.py'
   for base in [R/'code/gaohui_unet_pilot',R/'code/gaohui_unet_fa83bbe',R/'code/ruan_cloud_eval_v1_0/integration',Path(cfg.get('_directory',str(R)))]:
    p=base/module
    if p.is_file():provider_paths.add(p);break
 out['provider_sources']={str(p):p.read_text()[:18000] for p in provider_paths}
 out['recent_last_checkpoints']=[]
 for p in sorted((R/'results').rglob('last.pt')):
  row={'path':str(p.relative_to(R))}
  h=p.parent/'history.json'
  if h.exists():
   hist=json.loads(h.read_text())
   if isinstance(hist,list) and hist:row['epoch']=hist[-1].get('epoch')
  out['recent_last_checkpoints'].append(row)
try:
 import torch
 out['gpu']={'torch':str(torch.__version__),'cuda':torch.cuda.is_available(),'name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
except Exception as e:out['gpu']={'error':str(e)}
print(json.dumps(out,ensure_ascii=False))
"""
args=[r'C:\Windows\System32\OpenSSH\ssh.exe','-p','32944','-i',str(K/'paper1_deploy_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(K/'known_hosts').replace('\\','/'),'root@connect.westc.seetacloud.com','/root/miniconda3/bin/python -']
r=subprocess.run(args,input=remote,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=45)
if r.returncode:raise RuntimeError(r.stderr)
(Path(__file__).resolve().parent/'新地址实况_32944_20261116.json').write_text(r.stdout,encoding='utf-8')
print(r.stdout)
