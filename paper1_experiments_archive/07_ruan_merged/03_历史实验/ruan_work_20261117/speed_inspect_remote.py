from pathlib import Path
import subprocess,json,os
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117')
h=p/'runs/B_mul/history.json';hist=json.loads(h.read_text()) if h.exists() else []
out={'B_mul_epochs':len(hist),'recent_epoch_seconds':[r['seconds'] for r in hist[-5:]],'gpu':subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,power.limit','--format=csv,noheader'],capture_output=True,text=True).stdout,'processes':subprocess.run(['ps','-eo','pid,ppid,pcpu,psr,args'],capture_output=True,text=True).stdout,'cgroup_cpu':{str(q):q.read_text() for q in [Path('/sys/fs/cgroup/cpu.max'),Path('/sys/fs/cgroup/cpuset.cpus.effective')] if q.exists()},'affinity':sorted(os.sched_getaffinity(0))}
out['processes']='\n'.join(s for s in out['processes'].splitlines() if any(t in s for t in ['train.py','spawn_main','freeze_engineering']))
print(json.dumps(out))
