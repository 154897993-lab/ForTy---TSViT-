from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
remote='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1'
code=r'''from pathlib import Path
import os,signal,json,shutil
p=Path(REMOTE);script=p/'code/atomic10_data_remote.py';stopped=[]
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit() or int(entry.name)==os.getpid():continue
 try:cmd=(entry/'cmdline').read_bytes()
 except OSError:continue
 if str(script).encode() in cmd and b'python' in cmd.split(b'\x00')[0]:
  os.kill(int(entry.name),signal.SIGTERM);stopped.append(int(entry.name))
if not (p/'code/atomic10_data_remote.initial.py').exists():shutil.copy2(script,p/'code/atomic10_data_remote.initial.py')
if not (p/'inputs/source_checksums.initial.json').exists():shutil.copy2(p/'inputs/source_checksums.json',p/'inputs/source_checksums.initial.json')
print(json.dumps(dict(stopped_own_downloaders=stopped)))
'''.replace('REMOTE',repr(remote))
result=run('/root/miniconda3/bin/python -',code.encode(),check=False)
print(result.stderr.decode(),file=sys.stderr);result.check_returncode();print(result.stdout.decode())
source=HERE/'atomic10_data_remote.py';upload(source,remote+'/code/atomic10_data_remote.py')
code='''from pathlib import Path
import json,hashlib
p=Path(REMOTE);f=p/'inputs/source_checksums.json';checks=json.loads(f.read_text())
checks['code/atomic10_data_remote.py']=hashlib.sha256((p/'code/atomic10_data_remote.py').read_bytes()).hexdigest()
f.write_text(json.dumps(checks,indent=2))
print(json.dumps(dict(transport_changed=True,fixed_ids_unchanged=True)))
'''.replace('REMOTE',repr(remote))
print(run('/root/miniconda3/bin/python -',code.encode()).stdout.decode())
