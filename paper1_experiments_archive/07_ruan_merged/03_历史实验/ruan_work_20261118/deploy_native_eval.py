from pathlib import Path
import sys,base64,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
worker=Path(__file__).parent/'run_native_main_remote.py'
content=base64.b64encode(worker.read_bytes()).decode()
code=f'''from pathlib import Path
import base64,subprocess,json
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
w=t/'run_native_main.py'
assert not w.exists(),'No duplicate launch'
w.write_bytes(base64.b64decode({content!r}))
with (t/'evaluation_job.log').open('wb') as f:
 p=subprocess.Popen(['/root/miniconda3/bin/python',str(w)],cwd=t,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({{'pid':p.pid,'log':str(t/'evaluation_job.log')}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),check=False)
print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
