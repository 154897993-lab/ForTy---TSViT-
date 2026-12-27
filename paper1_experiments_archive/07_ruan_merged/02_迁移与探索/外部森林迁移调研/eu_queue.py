import os,time,json,csv,subprocess,sys,collections
from pathlib import Path
p=Path.home()/'eu18';os.chdir(p)
def run(script,log):
 with open(log,'a') as f:
  return subprocess.run(['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','PYTHONPATH='+str(p/'sdk'),str(Path.home()/'flair-direct-seed13/.venv/bin/python'),'-u',script],stdout=f,stderr=subprocess.STDOUT).returncode
def active(script):
 for c in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   if (c.parent/'cwd').resolve()==p and script.encode() in c.read_bytes().split(b'\0') and c.parent.name!=str(os.getpid()):return True
  except OSError:pass
 return False
def launch(name):
 with open(name+'.watch.log','a') as f:subprocess.Popen(['env','PYTHONPATH=lib','python3','-u',name+'.py'],stdout=f,stderr=subprocess.STDOUT)
count=collections.Counter()
while True:
 s=json.loads(Path('state.json').read_text())
 print(time.ctime(),s['completed'],s['s3_objects'],Path('aux.done').exists(),flush=True)
 if s['completed'] and Path('aux.done').exists():break
 for name,required in [('eu_legacy',sum(1 for _ in open('legacy/progress.csv'))-1<json.loads(Path('eu_run/counts.json').read_text())['alternate_status']['no_alt']),('eu_final',not s['completed']),('support2',not Path('aux.done').exists())]:
  if required and not active(name+'.py') and count[name]<3:
   count[name]+=1;launch(name)
 time.sleep(45)
for j in range(3):
 if not run('eu_eval.py','inference.log'):
  print('INFERENCE_FINISHED',flush=True);break
 time.sleep(20)
else:raise RuntimeError('inference failed')
