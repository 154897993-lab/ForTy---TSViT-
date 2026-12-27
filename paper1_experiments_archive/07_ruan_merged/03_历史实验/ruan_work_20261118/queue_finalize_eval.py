from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
encoded=base64.b64encode((Path(__file__).parent/'finalize_formal_eval_remote.py').read_bytes()).decode()
watch='''from pathlib import Path
import json,time,subprocess,sys
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
for attempt in range(240):
 state=json.loads((t/'derived_job_status.json').read_text())['status']
 if state=='COMPLETED':sys.exit(subprocess.call(['/root/miniconda3/bin/python',str(t/'finalize_formal_eval.py')]))
 if state=='FAILED':raise RuntimeError('Derived evaluation failed; do not publish')
 time.sleep(5)
raise TimeoutError('Derived job not completed within 20 minutes')
'''
watch64=base64.b64encode(watch.encode()).decode()
code=f'''from pathlib import Path
import base64,subprocess,json
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
p=t/'finalize_formal_eval.py';assert not p.exists();p.write_bytes(base64.b64decode({encoded!r}))
w=t/'finalize_when_done.py';w.write_bytes(base64.b64decode({watch64!r}))
with (t/'finalize_job.log').open('wb') as f:
 proc=subprocess.Popen(['/root/miniconda3/bin/python',str(w)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'status':'QUEUED_AFTER_DERIVED','pid':proc.pid}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),check=False);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
