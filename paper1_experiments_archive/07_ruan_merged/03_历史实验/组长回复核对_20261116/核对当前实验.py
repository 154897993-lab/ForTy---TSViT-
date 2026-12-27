from pathlib import Path
import subprocess,json
K=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115')
remote=r"""from pathlib import Path
import json,hashlib
R=Path('/root/autodl-tmp/paper1_forty_unet')
out={'data_directories':[p.name for p in (R/'data').iterdir() if p.is_dir()],'examined_runs':[]}
for n in ['B_ind_b8_e100','B_ovl_b8_e100','B_ovl_D_b8_e100','A_b8_e100']:
 P=R/'results/sweep500_cloud_20261115'/n
 f=P/'protocol.json'
 if not f.exists():continue
 c=json.loads(f.read_text());row={'run':n,'data':c.get('data'),'clouds':c.get('clouds'),'evaluation':c.get('evaluation'),'training':c.get('training')}
 out['examined_runs'].append(row)
 provider=c.get('clouds',{}).get('provider')
 if provider and c.get('_directory'):
  module=provider.split(':')[0].replace('.','/')+'.py'
  for base in [Path(c['_directory']),R/'code/gaohui_unet_pilot',R/'code/ruan_cloud_eval_v1_0/integration']:
   source=base/module
   if source.exists():
    lines=source.read_text().splitlines()
    row['provider_source']=str(source)
    row['mask_source_excerpts']=[str(i+1)+': '+s for i,s in enumerate(lines) if any(w in s.lower() for w in ['_make_mask','smooth_noise','ruan_cloud','vendor_cloud','real_cloud','s2_mask','export_masks','protocol'])][:25]
    break
f=R/'docs/ruan_protocol_v2_20261115/independent_fit50_result.json'
out['our_independent32']=json.loads(f.read_text()) if f.exists() else None
f=R/'docs/ruan_protocol_v2_20261115/independent32_input_proof.json'
out['our_independent32_input']=json.loads(f.read_text()) if f.exists() else None
print(json.dumps(out,ensure_ascii=False))
"""
args=[r'C:\Windows\System32\OpenSSH\ssh.exe','-p','45362','-i',str(K/'paper1_deploy_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UserKnownHostsFile='+str(K/'known_hosts').replace('\\','/'),'root@connect.weste.seetacloud.com','/root/miniconda3/bin/python -']
r=subprocess.run(args,input=remote,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=40)
if r.returncode:raise RuntimeError(r.stderr)
(Path(__file__).resolve().parent/'当前实验协议快照.json').write_text(r.stdout,encoding='utf-8')
print(r.stdout)
