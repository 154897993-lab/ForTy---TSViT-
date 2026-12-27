from collect_adaptive10 import *
s=Path("audit17.py").read_text().replace("len(h)==11","len(h)==2")
s="""import zipfile, ast, csv, json
from pathlib import Path
import numpy as np
SEEDS=(13,14,15)
STAGES=(1,)
"""+Path("collect_adaptive10.py").read_text().split("def fetch")[0][:0]+"def metrics"+Path("collect_adaptive10.py").read_text().split("def metrics")[1].split("def collect")[0]+"""
for name in ['fourSpot']:
"""+'\n'.join('    '+line for line in (s[s.index("root=Path"):s.index("if not (root")]+s[s.index("log=Path"):s.index("with zipfile.ZipFile")]).splitlines())
p=subprocess.run(SSH+["cd ~/flair-direct-seed13 && .venv/bin/python -"],input=s.encode(),capture_output=True,timeout=60)
print(p.stderr.decode()[-400:],p.stdout.decode()[-650:])
p.check_returncode()
b=subprocess.check_output(SSH+["cd ~/flair-direct-seed13 && tar czf - fourSpot/{summary.csv,*.tar.txt,13/log.json,14/log.json,15/log.json}"],timeout=60)
with tarfile.open(fileobj=io.BytesIO(b)) as t:
 assert len(t.getnames())==7
 t.extractall(filter='data')

