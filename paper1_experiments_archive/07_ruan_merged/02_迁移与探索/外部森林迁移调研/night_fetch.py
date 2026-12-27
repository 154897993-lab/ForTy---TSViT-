import gzip,json,csv,subprocess,hashlib,concurrent.futures as cf
from pathlib import Path
from flair_prepare_main import MODES
m,t=json.load(gzip.open('night_meta.gz','rt'))
domains=sorted({r.split('_')[0] for r in m})
rows=list(csv.DictReader(open('six_index.csv',encoding='utf-8-sig')))
def fetch(r):
 p=Path('night')/Path(r['archive']).name
 if not p.exists():
  tmp=p.with_suffix('.part')
  subprocess.run(['curl','-fsSL','--retry','5','--retry-all-errors','--max-time','600','-o',str(tmp),r['download_url']],check=True)
  assert tmp.stat().st_size==int(r['bytes']) and hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()==r['sha256']
  tmp.replace(p)
  print('OK',p,flush=True)
with cf.ThreadPoolExecutor(3) as pool:
 jobs=[pool.submit(fetch,r) for d in domains for r in rows if r['domain_year']==d and r['modality'] in MODES]
 for j in jobs:j.result()
