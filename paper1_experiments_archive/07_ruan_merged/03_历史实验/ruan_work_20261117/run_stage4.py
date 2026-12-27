from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));from dispatch import REMOTE,G,py,upload

if __name__=='__main__':
    upload(ROOT/'task04_code.tar',REMOTE+'/task04_code.tar')
    print(py("from pathlib import Path\nimport tarfile\np=Path("+repr(REMOTE)+")\nwith tarfile.open(p/'task04_code.tar') as t:t.extractall(p,filter='data')"))
    upload(ROOT/'stage4_run_remote.py',REMOTE+'/task04_paired/stage4_run_remote.py')
    code="""from pathlib import Path
import subprocess,json,os
p=Path(REMOTE)/'task04_paired';pid=p/'driver.pid'
if pid.exists() and Path('/proc/'+pid.read_text()+'/cmdline').exists():
 print('Already running');raise SystemExit
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
with (p/'driver.log').open('a') as f:
 proc=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(p/'stage4_run_remote.py')],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=p,start_new_session=True,env=env)
pid.write_text(str(proc.pid));print(json.dumps({'pid':proc.pid,'log':str(p/'driver.log')}))
""".replace('REMOTE',repr(REMOTE));print(py(code))
