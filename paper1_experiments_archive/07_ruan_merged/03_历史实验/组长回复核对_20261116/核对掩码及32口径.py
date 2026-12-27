from pathlib import Path
import subprocess,json
K=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115')
remote=r"""from pathlib import Path
import json
R=Path('/root/autodl-tmp/paper1_forty_unet');C=R/'code/gaohui_unet_pilot'
out={}
f=C/'ruan_vendor/vendor/cloud_haze.py'
if f.exists():
 lines=f.read_text().splitlines();out['mask_generator_evidence']=[]
 for i,line in enumerate(lines):
  if 'def _make_mask' in line or 'field = _smooth_noise_field(rng' in line:
   out['mask_generator_evidence'].append({'file':str(f),'line':i+1,'excerpt':'\n'.join(lines[max(0,i-1):i+14])})
f=C/'pipeline.py'
if f.exists():
 lines=f.read_text().splitlines()
 out['season_interface_evidence']=[str(i+1)+': '+line for i,line in enumerate(lines) if any(k in line for k in ['seasons_per_sample','2 <=','<= 4','len(seasons)','required =','scope ==','applied'])]
for n in ['evidence_fit32_acceptance_20261116','stage1_train32_fit50_acceptance/independent_ruan_fa83bbe_20261115']:
 f=R/'results'/n/'fit_acceptance.json'
 if f.exists():out[n]=json.loads(f.read_text())
print(json.dumps(out,ensure_ascii=False))
"""
args=[r'C:\Windows\System32\OpenSSH\ssh.exe','-p','32944','-i',str(K/'paper1_deploy_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UserKnownHostsFile='+str(K/'known_hosts').replace('\\','/'),'root@connect.westc.seetacloud.com','/root/miniconda3/bin/python -']
r=subprocess.run(args,input=remote,text=True,encoding='utf-8',capture_output=True,timeout=30)
if r.returncode:raise RuntimeError(r.stderr)
(Path(__file__).resolve().parent/'C组来源与32口径_实证_32944.json').write_text(r.stdout,encoding='utf-8')
print(r.stdout)
