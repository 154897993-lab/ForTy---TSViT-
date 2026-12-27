from pathlib import Path
import json,time,datetime
R=Path('/root/autodl-tmp/paper1_forty_unet')
out={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'runs':[],'processes':[]}
for root in sorted(R.glob('results/P2*')):
 if not root.is_dir():continue
 for run in sorted(root.iterdir()):
  p=run/'history.json'
  if not p.is_file():continue
  try:
   h=json.loads(p.read_text())
   if not isinstance(h,list):continue
   secs=[float(x['seconds']) for x in h if x.get('seconds') is not None]
   out['runs'].append({'run':str(run),'epochs':len(h),'last_epoch':h[-1].get('epoch') if h else 0,'sum_epoch_seconds':sum(secs),'mean_epoch_seconds':sum(secs)/len(secs) if secs else None,'recent10_mean_seconds':sum(secs[-10:])/len(secs[-10:]) if secs else None,'history_age_seconds':time.time()-p.stat().st_mtime})
  except (OSError,ValueError,TypeError) as e:out['runs'].append({'run':str(run),'read_error':str(e)})
for proc in Path('/proc').iterdir():
 if proc.name.isdigit():
  try:
   cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
   if 'run_experiments.py' in cmd or 'train.py' in cmd:out['processes'].append({'pid':proc.name,'command':cmd})
  except OSError:pass
print(json.dumps(out,ensure_ascii=False))
