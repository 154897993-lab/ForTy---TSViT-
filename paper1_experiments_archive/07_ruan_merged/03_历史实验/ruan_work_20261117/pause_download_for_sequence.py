from pathlib import Path
import os,signal,json,time
p=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116')
pid=int((p/'04_logs/job.pid').read_text());cmd=Path('/proc/'+str(pid)+'/cmdline')
out={'reason':'user explicitly requested tasks 1 through 7 sequentially; resume data at task5',
     'completed_files_preserved':True,'time':time.time(),'pid':pid}
if cmd.exists():
    raw=cmd.read_bytes()
    if b'ruan_p2_candidate_20261116/code/data_job.py' not in raw or b'--workers' not in raw:
        raise RuntimeError('PID no longer matches this download task; do not signal it')
    os.kill(pid,signal.SIGTERM);out['terminated_only_own_download_process']=True
else:out['process_already_stopped']=True
out['verified_new_train']=sum(1 for f in (p/'01_source_records/receipts/train').glob('*.json') if json.loads(f.read_text()).get('crc32c_verified'))
(p/'04_logs/sequential_pause.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
