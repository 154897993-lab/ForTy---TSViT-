from pathlib import Path
import json,subprocess,time
root=Path('/root/autodl-tmp/paper1_forty_unet');out=root/'gaohui_verify_20261117_data_check';result=out/'data_check.json'
report={'output_dir_exists':out.exists(),'result_exists':result.exists(),'processes':[]}
if result.exists():
 report['result']=json.loads(result.read_text());report['result_modified_seconds_ago']=round(time.time()-result.stat().st_mtime,1)
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=(p/'cmdline').read_bytes()
  if b'gaohui_verify_20261117_data_check' not in args or b'python' not in args.split(b'\0')[0]:continue
  r=subprocess.run(['ps','-p',p.name,'-o','pid,etimes,pcpu,comm'],capture_output=True,text=True)
  io={a:int(b) for a,b in (line.split(':') for line in (p/'io').read_text().splitlines())}
  report['processes'].append({'ps':r.stdout,'bytes_read_by_process':io.get('rchar'),'thread_count':sum(1 for _ in (p/'task').iterdir())})
 except (OSError,ValueError):pass
print(json.dumps(report,ensure_ascii=False))
