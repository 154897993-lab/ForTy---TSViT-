"""Recover the authorized local freeze preparation without depending on a removable drive."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib,shutil,traceback

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['RUAN_POPULATION_ROOT'])
ROOT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE))
from local_population_scan import save

def status(stage,**extra):
    save(ROOT/'workflow_status.json',{'stage':stage,'updated_unix':time.time(),'pid':os.getpid(),
      'root':str(ROOT),'local':True,'official_test_accessed':False,'uploaded':False,
      'P2_allowed':False,'final_destination':r'G:\第一篇论文\19_本地正式冻结_20261117',**extra})

def run(script,*args):
    with (ROOT/'workflow.log').open('a',encoding='utf-8') as log:
        child=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(HERE/script),*args],
           stdout=log,stderr=log,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        save(ROOT/'child_process.json',{'script':script,'pid':child.pid,'started_unix':time.time()})
        rc=child.wait()
        if rc:raise RuntimeError(f'{script} exited {rc}; inspect workflow.log; completed shards retained')

try:
    for name in ['local_population_scan.py','local_population_verify_pilot.py','recover_local_freeze.py']:
        shutil.copy2(HERE/name,ROOT/name)
    save(ROOT/'source_hashes.json',{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
      for name in ['local_population_scan.py','local_population_verify_pilot.py','recover_local_freeze.py']})
    if not (ROOT/'pilot_complete.json').exists():
        status('RECOVERY_PILOT_RUNNING');run('local_population_scan.py','--pilot')
    check=ROOT/'pilot_independent_verification.json'
    if not check.exists() or json.loads(check.read_text())['status']!='PASS':
        status('INDEPENDENT_PILOT_VERIFICATION_RUNNING');run('local_population_verify_pilot.py')
    status('FULL_SCAN_RUNNING');run('local_population_scan.py')
    status('FULL_SCAN_DONE_AGGREGATION_PENDING')
except Exception as exc:
    status('INTERRUPTED',error=str(exc))
    with (ROOT/'workflow.log').open('a',encoding='utf-8') as log:traceback.print_exc(file=log)
    raise
