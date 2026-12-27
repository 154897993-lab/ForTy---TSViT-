from pathlib import Path
import subprocess,json,time
def stats():
 p=Path('/sys/fs/cgroup/cpu.stat')
 return dict((a,int(b)) for a,b in (s.split() for s in p.read_text().splitlines())) if p.exists() else {}
a=stats();t=time.monotonic();time.sleep(2);b=stats();elapsed=time.monotonic()-t
ps=subprocess.run(['ps','-eo','pid,ppid,pcpu,pmem,etimes,comm','--sort=-pcpu'],capture_output=True,text=True).stdout.splitlines()[:13]
known=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  cmd=(p/'cmdline').read_bytes()
  if b'paper1_forty_unet' in cmd:
   kind='engineering_training' if b'train.py' in cmd else 'population_scan' if b'population' in cmd else 'evaluation' if b'evaluate_v2.py' in cmd else 'other_project_process'
   known.append({'pid':int(p.name),'kind':kind})
 except OSError:pass
mem=Path('/sys/fs/cgroup/memory.current');limit=Path('/sys/fs/cgroup/memory.max')
print(json.dumps({'container_cpu_cores_used_over_2s':round((b.get('usage_usec',0)-a.get('usage_usec',0))/1e6/elapsed,2),'cpu_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'throttled_microseconds_delta':b.get('throttled_usec',0)-a.get('throttled_usec',0),'memory_current_GiB':round(int(mem.read_text())/2**30,2),'memory_limit':limit.read_text().strip(),'top_processes':ps,'project_processes':known,'gpu':subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout}))
