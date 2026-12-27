from pathlib import Path
import sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));from dispatch import REMOTE,upload,py
upload(P/'freeze_engineering_remote.py',REMOTE+'/freeze_engineering_remote.py')
print(py('''from pathlib import Path
import subprocess,json,os
r=Path(REMOTE);p=r/'freeze_execution_20261117';p.mkdir(exist_ok=True)
pidfile=p/'driver.pid'
if pidfile.exists():
 c=Path('/proc/'+pidfile.read_text()+'/cmdline')
 if c.exists() and b'freeze_engineering_remote.py' in c.read_bytes():print(json.dumps({'already_running':pidfile.read_text()}));raise SystemExit
if (p/'completion.json').exists() or (p/'runs').exists():raise RuntimeError('Existing execution; inspect before restarting')
with (p/'driver.log').open('a') as f:
 child=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(r/'freeze_engineering_remote.py')],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1'})
pidfile.write_text(str(child.pid));print(json.dumps({'started_pid':child.pid,'output':str(p)}))
'''.replace('REMOTE',repr(REMOTE))))
