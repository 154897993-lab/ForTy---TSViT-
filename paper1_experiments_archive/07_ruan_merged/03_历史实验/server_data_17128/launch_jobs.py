import pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from server_access import run,upload,ROOT
from control import REMOTE,deploy,start
code="""import os,signal,pathlib,json
p=pathlib.Path(REMOTE)
receipts=[]
for f in (p/'01_source_records/receipts').rglob('*.json'):
 r=json.loads(f.read_text());receipts.append({'sample_id':r['sample_id'],'crc32c_verified':r.get('crc32c_verified'),'action':r.get('action')})
print(json.dumps({'verified_first_receipts':receipts}))
pid=3653
cmd=pathlib.Path('/proc/'+str(pid)+'/cmdline')
if cmd.exists() and b'ruan_p2_candidate_20261116/code/data_job.py' in cmd.read_bytes() and b'--limit' in cmd.read_bytes():
 os.kill(pid,signal.SIGTERM)
 (p/'03_audit/first_smoke_record.json').write_text(json.dumps({'smoke_stopped_for_request_optimization':True,'receipts':receipts}))
 print('Stopped only the initial 3-record smoke process; completed files retained')
""".replace('REMOTE',repr(REMOTE))
print(run('/root/miniconda3/bin/python -',code.encode()).stdout.decode())
deploy()
upload(ROOT/'pilot_audit.py',REMOTE+'/code/pilot_audit.py')
start()
print(run('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /root/miniconda3/bin/python '+REMOTE+'/code/pilot_audit.py').stdout.decode())
