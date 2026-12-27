"""Finite task watcher for recovery then acceptance; no scheduled automation."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
JOB=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116')
TASK=ROOT/'task05_data_acceptance'
TASK.mkdir(exist_ok=True)
while not (JOB/'03_audit/completion.json').exists():
 pid=int((JOB/'04_logs/job.pid').read_text())
 proc=Path('/proc/'+str(pid));cmd=proc/'cmdline'
 alive=cmd.exists() and b'code/data_job.py' in cmd.read_bytes()
 status={'stage':'waiting_for_recovery','download_pid':pid,'download_alive':bool(alive),'time':time.time()}
 (TASK/'supervisor_status.json').write_text(json.dumps(status))
 if not alive:
  status['stage']='STOPPED_RECOVERY_NEEDS_INSPECTION'
  (TASK/'supervisor_status.json').write_text(json.dumps(status));raise RuntimeError('Downloader exited without completion; inspect errors before retry')
 time.sleep(15)
print('Recovery completed; start sequential final data acceptance',flush=True)
rc=subprocess.call([sys.executable,'-u',str(ROOT/'stage5_finalize_remote.py')])
if rc:raise SystemExit(rc)
print('Stage5 finished; data remains on server; stages6/7 await their turn',flush=True)
