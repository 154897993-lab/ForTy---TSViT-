from pathlib import Path
import json,hashlib,os
R=Path('/root/autodl-tmp/paper1_forty_unet')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out={'runs':[],'json_files':[],'processes':[]}
for base in [R/'experiments',R/'runs',R/'results',R/'contracts',R/'review']:
 if base.exists():
  for p in base.rglob('*.json'):
   if any(x in str(p) for x in ['site-packages','package30','predictions']):continue
   if p.stat().st_size<100000:
    out['json_files'].append({'path':str(p),'sha256':sha(p),'content':json.loads(p.read_text(encoding='utf-8-sig'))})
for p in R.rglob('best.pt'):
 if any(x in str(p) for x in ['site-packages','task03_real_interface','engineering100','gaohui_unet_pilot']):continue
 out['runs'].append({'path':str(p),'size':p.stat().st_size,'sha256':sha(p),'history':str(p.parent/'history.csv'),'mtime':p.stat().st_mtime})
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:
   args=(p/'cmdline').read_bytes().split(b'\0');s=' '.join(x.decode(errors='replace') for x in args)
   if s and any(w in s for w in ['train.py','run_experiments','evaluate_v2','pre3000']):out['processes'].append({'pid':p.name,'cmd':s})
  except (OSError,PermissionError):pass
print(json.dumps(out,ensure_ascii=False))
