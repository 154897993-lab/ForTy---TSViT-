import eu_eval as e,tempfile
from pathlib import Path
e.out=Path(tempfile.mkdtemp());e.put=lambda *a:None
for name in ('s3_paired.csv','legacy/pairs.csv'):
 print(name,e.offset(e.read(name)[0]['clear_scl']))
p=e.plan()
for x,r in list(p.items())[:2]:
 print(x,e.load(r)[-1])
