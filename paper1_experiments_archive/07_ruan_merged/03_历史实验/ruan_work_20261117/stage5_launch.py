from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from dispatch import REMOTE,py,upload

code='''from pathlib import Path
import json,os,subprocess
p=Path(REMOTE)/'task05_data_acceptance';p.mkdir(exist_ok=True)
if (p/'completion.json').exists():print((p/'completion.json').read_text());raise SystemExit
pidfile=p/'supervisor.pid'
if pidfile.exists():
 pid=int(pidfile.read_text());cmd=Path('/proc/'+str(pid)+'/cmdline')
 if cmd.exists() and b'stage5_supervisor.py' in cmd.read_bytes():print(json.dumps({'already_running':pid}));raise SystemExit
env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
with (p/'supervisor.log').open('ab',buffering=0) as log:
 child=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(Path(REMOTE)/'stage5_supervisor.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True)
pidfile.write_text(str(child.pid));print(json.dumps({'stage5_supervisor_started':child.pid}))
'''
if __name__=='__main__':
 upload(ROOT/'stage5_finalize_remote.py',REMOTE+'/stage5_finalize_remote.py')
 upload(ROOT/'stage5_supervisor.py',REMOTE+'/stage5_supervisor.py')
 print(py(code.replace('REMOTE',repr(REMOTE))))
