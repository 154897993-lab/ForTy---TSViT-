from pathlib import Path
import json,time,subprocess,sys,psutil,os
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));from local_population_scan import ROOT,save
deadline=time.time()+1800
save(ROOT/'workflow_status.json',{'stage':'WAITING_INDEPENDENT_PILOT_CHECK','local':True,'official_test_accessed':False,'uploaded':False})
while not (ROOT/'pilot_independent_verification.json').exists():
 processes=[]
 for proc in psutil.process_iter(['pid','cmdline']):
  try:
   if any(str(a).endswith('local_population_verify_pilot.py') for a in (proc.info['cmdline'] or [])):processes.append(proc.pid)
  except (psutil.NoSuchProcess,psutil.AccessDenied):pass
 if not processes or time.time()>deadline:raise RuntimeError('Independent pilot check not complete; inspect network/error output. Full scan not started.')
 time.sleep(5)
assert json.loads((ROOT/'pilot_independent_verification.json').read_text())['status']=='PASS'
save(ROOT/'workflow_status.json',{'stage':'FULL_SCAN_RUNNING','local':True,'official_test_accessed':False,'uploaded':False})
with (ROOT/'full_scan.log').open('a',encoding='utf-8') as f:
 child=subprocess.Popen([sys.executable,'-I','-B','-X','utf8',str(P/'local_population_scan.py')],stdout=f,stderr=f,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
 (ROOT/'local_scan.pid').write_text(str(child.pid));rc=child.wait()
if rc:raise RuntimeError('Full scan incomplete; preserve completed shards and inspect failure logs')
save(ROOT/'workflow_status.json',{'stage':'FULL_SCAN_DONE_AGGREGATION_AND_FREEZE_REVIEW_PENDING','local':True,'official_test_accessed':False,'uploaded':False})
