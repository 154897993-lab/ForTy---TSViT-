from pathlib import Path
import subprocess,json
K=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115')
remote=r"""from pathlib import Path
import json,os
R=Path('/root/autodl-tmp/paper1_forty_unet')
out={'project_exists':R.exists(),'data':[],'runs':[],'active_project_jobs':[]}
if R.exists():
 for d in (R/'data').iterdir():
  if d.is_dir():
   root=d/'prepared' if (d/'prepared').exists() else d
   out['data'].append({'name':d.name,'train':len(list((root/'train').glob('*.npz'))),'validation':len(list((root/'validation').glob('*.npz')))})
 for f in sorted((R/'results').rglob('history.json')):
  d=f.parent
  try:
   h=json.loads(f.read_text())
   if not isinstance(h,list) or not h:continue
   cfg=json.loads((d/'protocol.json').read_text()) if (d/'protocol.json').exists() else {}
   run=json.loads((d/'run.json').read_text()) if (d/'run.json').exists() else {}
   out['runs'].append({'path':str(d.relative_to(R)),'last_epoch':h[-1].get('epoch'),'planned_epochs':cfg.get('training',{}).get('epochs'),'batch':cfg.get('training',{}).get('batch_size'),'sample_counts':run.get('sample_counts',cfg.get('data',{}).get('expected_counts')),'last_checkpoint':(d/'last.pt').exists()})
  except Exception as e:out['runs'].append({'path':str(d),'error':str(e)})
 for d in Path('/proc').iterdir():
  if not d.name.isdigit():continue
  try:
   args=(d/'cmdline').read_bytes().decode(errors='replace').split('\0')
   if any(str(R) in a for a in args) and any(a.endswith(('train.py','run_experiments.py','fit_train32.py')) for a in args):
    out['active_project_jobs'].append({'pid':d.name,'script':next(a for a in args if a.endswith('.py'))})
  except OSError:pass
print(json.dumps(out,ensure_ascii=False))
"""
args=[r'C:\Windows\System32\OpenSSH\ssh.exe','-p','32944','-i',str(K/'paper1_deploy_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UserKnownHostsFile='+str(K/'known_hosts').replace('\\','/'),'root@connect.westc.seetacloud.com','/root/miniconda3/bin/python -']
r=subprocess.run(args,input=remote,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=35)
result={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
(Path(__file__).resolve().parent/'当前进度实况_20261116.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
