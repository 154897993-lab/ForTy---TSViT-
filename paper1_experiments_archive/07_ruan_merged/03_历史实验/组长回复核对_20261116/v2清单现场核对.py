from pathlib import Path
import subprocess,json
K=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115')
remote=r"""from pathlib import Path
import json,hashlib
R=Path('/root/autodl-tmp/paper1_forty_unet');C=R/'code/gaohui_unet_pilot'
out={'batch32_cells':[],'data_packages':[]}
for n in ['A_b32_e100','B_ind_D_b32_e100','B_ovl_b32_e100','B_ovl_D_b32_e100']:
 d=R/'results/sweep500_cloud_20261115'/n
 row={'run':n,'exists':d.exists()}
 for f,k in [('protocol.json','config'),('run.json','run')]:
  if (d/f).exists():
   z=json.loads((d/f).read_text())
   if k=='config':row.update(batch=z.get('training',{}).get('batch_size'),epochs=z.get('training',{}).get('epochs'),data_counts=z.get('data',{}).get('expected_counts'),eval_manifest_sha=z.get('evaluation',{}).get('manifest_sha256'))
   else:row['run_group']=z.get('group')
 if (d/'history.json').exists():
  h=json.loads((d/'history.json').read_text());row['last_history_epoch']=h[-1].get('epoch') if h else None
 row['last_checkpoint_exists']=(d/'last.pt').exists()
 out['batch32_cells'].append(row)
for d in (R/'data').iterdir():
 if (d/'prepared').is_dir():out['data_packages'].append({'name':d.name,'train':len(list((d/'prepared/train').glob('*.npz'))),'validation':len(list((d/'prepared/validation').glob('*.npz')))})
f=C/'pipeline.py'
if f.exists():
 t=f.read_text();i=t.find('def boundary_mask(');j=t.find('\ndef ',i+5)
 out['boundary_code']=t[i:j]
f=C/'ruan_vendor/src/training_clouds.py'
if f.exists():out['training_cloud_code']=f.read_text()
D=R/'data/forty_train500_val500_v1_0_20261115'
f=D/'02_固定清单/eval_manifest_v1.0.csv'
import csv
with f.open(encoding='utf-8-sig',newline='') as h:rows=list(csv.DictReader(h))
lu={(r['sample_id'],r['scene']):r for r in rows}
ids={r['sample_id'] for r in rows}
fields=['seasons','coverage_target','level','seed']
out['eval_manifest']={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'rows':len(rows),'ids':len(ids),'S2_S3_differences':{k:sum(lu[s,'S2'][k]!=lu[s,'S3'][k] for s in ids) for k in fields}}
out['fit_reports']=[]
for f in (R/'results').rglob('fit_acceptance.json'):
 z=json.loads(f.read_text());out['fit_reports'].append({'file':str(f.relative_to(R)),'samples':z.get('samples'),'epochs':z.get('checkpoint_epoch'),'miou':z.get('train_miou'),'accepted':z.get('accepted')})
print(json.dumps(out,ensure_ascii=False))
"""
args=[r'C:\Windows\System32\OpenSSH\ssh.exe','-p','32944','-i',str(K/'paper1_deploy_ed25519'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','UserKnownHostsFile='+str(K/'known_hosts').replace('\\','/'),'root@connect.westc.seetacloud.com','/root/miniconda3/bin/python -']
r=subprocess.run(args,input=remote,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=35)
if r.returncode:raise RuntimeError(r.stderr)
(Path(__file__).resolve().parent/'v2清单_现场核对证据.json').write_text(r.stdout,encoding='utf-8')
print(r.stdout)
