from pathlib import Path
import sys,tarfile,json
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));from dispatch import REMOTE,G,py,upload,download

if __name__=='__main__':
    archive=ROOT/'training_494ebd3.tar'
    with tarfile.open(archive,'w') as t:t.add(ROOT/'training_494ebd3',arcname='training_494ebd3')
    upload(archive,REMOTE+'/training_494ebd3.tar')
    print(py("from pathlib import Path\nimport tarfile\np=Path("+repr(REMOTE)+")\nwith tarfile.open(p/'training_494ebd3.tar') as t:t.extractall(p,filter='data')\n(p/'task03_real_interface').mkdir(exist_ok=True)"))
    for name in ['stage3_prepare_remote.py','stage3_run_remote.py']:upload(ROOT/name,REMOTE+'/task03_real_interface/'+name)
    r=py((ROOT/'stage3_prepare_remote.py').read_text(encoding='utf-8'));print(r)
    code="""from pathlib import Path
import subprocess,os,json
p=Path(REMOTE)/'task03_real_interface'
pid=p/'driver.pid'
if pid.exists() and Path('/proc/'+pid.read_text()+'/cmdline').exists():
 print(json.dumps({'already_running':int(pid.read_text())}));raise SystemExit
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
with (p/'driver.log').open('a') as f:
 proc=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(p/'stage3_run_remote.py')],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=p,start_new_session=True,env=env)
pid.write_text(str(proc.pid));print(json.dumps({'pid':proc.pid,'log':str(p/'driver.log')}))
""".replace('REMOTE',repr(REMOTE))
    print(py(code))
