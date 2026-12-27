from pathlib import Path
import os,time,json
R=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117');O=R/'performance';O.mkdir(exist_ok=True)
def snap():
 out={}
 for line in Path('/proc/stat').read_text().splitlines():
  s=line.split()
  if s[0].startswith('cpu') and s[0][3:].isdigit():
   v=list(map(int,s[1:9]));out[int(s[0][3:])]=(sum(v),v[3]+v[4])
 return out
parents=[];workers=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  cmd=(p/'cmdline').read_bytes();pid=int(p.name)
  if b'freeze_execution_20261117/configs/B_mul.json' in cmd and b'/train.py' in cmd:parents.append(pid)
 except (OSError,ValueError):pass
if len(parents)!=1:raise RuntimeError('Expected one active B_mul trainer')
pid=parents[0]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  status=dict(s.split(':',1) for s in (p/'status').read_text().splitlines() if ':' in s)
  if int(status['PPid'])==pid and b'spawn_main' in (p/'cmdline').read_bytes():workers.append(int(p.name))
 except (OSError,ValueError):pass
if len(workers)!=4:raise RuntimeError('Unexpected cloud worker count')
a=snap();time.sleep(2);b=snap();allowed=os.sched_getaffinity(pid);scores=[];seen=set()
for cpu in allowed:
 top=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
 key=((top/'physical_package_id').read_text().strip(),(top/'core_id').read_text().strip())
 delta=b[cpu][0]-a[cpu][0];idle=(b[cpu][1]-a[cpu][1])/max(delta,1)
 scores.append((idle,cpu,key))
chosen=[]
for idle,cpu,key in sorted(scores,reverse=True):
 if key in seen:continue
 seen.add(key);chosen.append((cpu,idle))
 if len(chosen)==12:break
if len(chosen)!=12:raise RuntimeError('Insufficient distinct physical cores')
mapping={pid:[q[0] for q in chosen[:4]]}
for i,w in enumerate(sorted(workers)):mapping[w]=[q[0] for q in chosen[4+i*2:6+i*2]]
backup=[]
for process,cpus in mapping.items():
 for t in (Path('/proc')/str(process)/'task').iterdir():
  try:
   tid=int(t.name);old=sorted(os.sched_getaffinity(tid));os.sched_setaffinity(tid,cpus);backup.append({'pid':process,'tid':tid,'before':old,'after':cpus})
  except ProcessLookupError:pass
history=json.loads((R/'runs/B_mul/history.json').read_text())
report={'time':time.time(),'method':'reversible OS CPU affinity only; worker count and model arithmetic unchanged','trainer':pid,'workers':workers,'cpu_mapping':mapping,'cores_and_observed_idle':chosen,'thread_changes':backup,'baseline_epoch':history[-1]['epoch'],'baseline_recent_seconds':[r['seconds'] for r in history[-5:]],'scientific_config_changed':False}
f=O/('affinity_trial_'+str(int(time.time()))+'.json');f.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='thread_changes'}))
