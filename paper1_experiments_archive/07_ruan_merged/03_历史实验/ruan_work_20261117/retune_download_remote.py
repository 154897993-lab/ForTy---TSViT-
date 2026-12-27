from pathlib import Path
import os,signal,json,time
p=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116')
pid=int((p/'04_logs/job.pid').read_text());cmd=Path('/proc/'+str(pid)+'/cmdline')
info={'reason':'network-bound download: increase only IO concurrency, preserve every verified record','old_pid':pid,'time':time.time()}
if cmd.exists():
 b=cmd.read_bytes()
 if b'ruan_p2_candidate_20261116/code/data_job.py' not in b:raise RuntimeError('Unexpected PID; do not signal')
 info['old_command']=b.decode(errors='replace').replace('\0',' ')
 os.kill(pid,signal.SIGTERM)
info['verified_downloaded_records']=sum(1 for f in (p/'01_source_records/receipts/train').glob('*.json') if json.loads(f.read_text()).get('crc32c_verified'))
(p/'04_logs'/('io_retune_'+str(int(time.time()))+'.json')).write_text(json.dumps(info,indent=2))
print(json.dumps(info))
