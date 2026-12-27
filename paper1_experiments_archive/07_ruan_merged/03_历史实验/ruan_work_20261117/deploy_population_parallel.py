"""Deploy disjoint server shards and resume the existing local G run safely."""
from pathlib import Path
import sys,os,json,time,hashlib,shutil,tarfile,subprocess,psutil,ast
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
BASE=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2')
ROOT=BASE/'run_data';CODE=BASE/'code'
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/population_parallel_20261117_v1'
ranges={'train':[[768,1023]],'validation':[[0,1023]]}
spec={'ranges':ranges,'official_test_accessed':False,'P2_allowed':False,'priority':'train_then_validation',
      'server_root':REMOTE,'local_root':str(ROOT),'created_unix':time.time()}
if (ROOT/'remote_ownership.json').exists():raise RuntimeError('Existing ownership: preserve and inspect before redeployment')
for split,bounds in ranges.items():
 for lo,hi in bounds:
  for k in range(lo,hi+1):
   if any((ROOT/'full'/split).glob(f'{k:05d}*')):raise RuntimeError('Do not reassign a started local shard')
build=HERE/'parallel_worker_bundle_v1'
if build.exists():raise RuntimeError('Preserve prior worker bundle')
build.mkdir()
for name in ['local_population_scan.py','population_remote_worker.py']:
 ast.parse((HERE/name).read_text());shutil.copy2(HERE/name,build/name)
(build/'training_494ebd3').mkdir()
shutil.copy2(HERE/'training_494ebd3/record_io.py',build/'training_494ebd3/record_io.py')
shutil.copy2(ROOT/'dataset_info.json',build/'dataset_info.json')
(build/'worker_assignment.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
hashes={str(p.relative_to(build)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in build.rglob('*') if p.is_file()}
(build/'worker_source_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
tarpath=HERE/'parallel_worker_bundle_v1.tar'
with tarfile.open(tarpath,'w') as z:
 for p in build.rglob('*'):
  if p.is_file():z.add(p,arcname=str(p.relative_to(build)))
digest=hashlib.sha256(tarpath.read_bytes()).hexdigest()
upload(tarpath,REMOTE+'_code.tar')
prepare="""from pathlib import Path
import json,tarfile,hashlib
p=Path(REMOTE)
if p.exists():raise RuntimeError('Preserve existing server worker directory')
tar=Path(str(p)+'_code.tar')
if hashlib.sha256(tar.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Deployment tar hash mismatch')
p.mkdir()
with tarfile.open(tar) as z:z.extractall(p,filter='data')
checks=json.loads((p/'worker_source_hashes.json').read_text())
for rel,digest in checks.items():
 if hashlib.sha256((p/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Worker source checksum mismatch')
print(json.dumps({'worker_bundle_verified':True,'files':len(checks)}))
""".replace('REMOTE',repr(REMOTE)).replace('EXPECTED',repr(digest))
response=run('/root/miniconda3/bin/python -',prepare.encode('utf-8'));print(response.stdout.decode(),flush=True)
state=json.loads((ROOT/'workflow_status.json').read_text());child=json.loads((ROOT/'child_process.json').read_text())
history=BASE/'source_history'/('parallel_'+str(int(time.time())));history.mkdir(parents=True)
for p in [CODE/'local_population_scan.py',ROOT/'workflow_status.json',ROOT/'scan_progress.json']:
 shutil.copy2(p,history/p.name)
for pid,name in [(state['pid'],'recover_local_freeze.py'),(child['pid'],'local_population_scan.py')]:
 try:
  proc=psutil.Process(pid)
  if not any(str(a).endswith(name) for a in proc.cmdline()):raise RuntimeError('Changed PID identity')
  proc.terminate();proc.wait(timeout=15)
 except psutil.NoSuchProcess:pass
shutil.copy2(HERE/'local_population_scan.py',CODE/'local_population_scan.py')
(ROOT/'remote_ownership.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
launch="""from pathlib import Path
import os,subprocess,json,time
p=Path(REMOTE)
env={**os.environ,'RUAN_POPULATION_ROOT':str(p/'run_data'),'RUAN_POPULATION_WORKERS':'48','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
with (p/'worker.log').open('ab') as log:
 proc=subprocess.Popen(['/root/miniconda3/bin/python','-u',str(p/'population_remote_worker.py')],cwd=p,env=env,stdout=log,stderr=log,start_new_session=True)
(p/'worker_pid.json').write_text(json.dumps({'pid':proc.pid,'started_unix':time.time()}))
print(json.dumps({'server_worker_pid':proc.pid}))
""".replace('REMOTE',repr(REMOTE))
response=run('/root/miniconda3/bin/python -',launch.encode('utf-8'));server_pid=json.loads(response.stdout)['server_worker_pid']
env={**os.environ,'RUAN_POPULATION_ROOT':str(ROOT),'RUAN_POPULATION_WORKERS':'48','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
def start(script,stem,cwd,custom_env):
 with (BASE/(stem+'.log')).open('a',encoding='utf-8') as out,(BASE/(stem+'_error.log')).open('a',encoding='utf-8') as err:
  return subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(script)],cwd=str(cwd),env=custom_env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
sync=start(HERE/'population_sync_remote.py','parallel_sync',HERE,os.environ.copy())
local=start(CODE/'recover_local_freeze.py','parallel_local',BASE,env)
result={'status':'LOCAL_AND_SERVER_DISJOINT_WORKERS_LAUNCHED','server_worker_pid':server_pid,
        'local_runner_pid':local.pid,'sync_pid':sync.pid,'ranges':ranges,
        'local_training_range':[0,767],'both_nodes_workers':48,'official_test_accessed':False,'P2_allowed':False}
(BASE/'并行分工与启动回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
