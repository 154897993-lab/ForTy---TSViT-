from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
worker='''from pathlib import Path
import json,time,subprocess,sys
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
for attempt in range(720):
 state=json.loads((t/'evaluation_job_status.json').read_text())['status']
 if state=='COMPLETED':
  sys.exit(subprocess.call(['/root/miniconda3/bin/python',str(t/'code/evaluate_derived_shared_p2.py')]))
 if state=='FAILED':raise RuntimeError('Main evaluation failed; derived evaluation not launched')
 time.sleep(5)
raise TimeoutError('Main evaluation did not finish within one hour')
'''
encoded=base64.b64encode(worker.encode()).decode()
code=f'''from pathlib import Path
import json,subprocess,base64
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2');w=t/'run_derived_after_main.py'
assert not w.exists(),'No duplicate launch';w.write_bytes(base64.b64decode({encoded!r}))
(t/'derived_job_status.json').write_text(json.dumps({{'status':'WAITING_FOR_MAIN'}}))
with (t/'derived_job.log').open('wb') as log:
 p=subprocess.Popen(['/root/miniconda3/bin/python',str(w)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'status':'QUEUED_AFTER_MAIN','pid':p.pid}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),check=False);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
