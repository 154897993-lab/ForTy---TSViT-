from pathlib import Path
import sys,json,hashlib,shutil
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,download
OUT=HERE/'31_新交接核对_v1';OUT.mkdir(exist_ok=True)
for name in ['new_handoff_probe_remote.py','verify_new_handoff_remote.py']:
 response=run('/root/miniconda3/bin/python -',(HERE/name).read_bytes(),check=False)
 (OUT/(name+'.stdout.txt')).write_bytes(response.stdout);(OUT/(name+'.stderr.txt')).write_bytes(response.stderr)
 if response.returncode:
  print(response.stderr.decode('utf-8','replace'));response.check_returncode()
 data=json.loads(response.stdout)
 (OUT/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(directory=str(OUT),D_review=json.loads((OUT/'verify_new_handoff_remote.py.json').read_text())['status']),ensure_ascii=False))
