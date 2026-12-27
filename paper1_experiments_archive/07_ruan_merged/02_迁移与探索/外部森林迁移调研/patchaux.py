from pathlib import Path
import signal,os,time
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if p.read_bytes().split(b'\0')[:3]==[b'python3',b'-u',b'eu_support.py'] and (p.parent/'cwd').resolve()==Path.cwd():os.kill(int(p.parent.name),signal.SIGTERM)
 except OSError:pass
time.sleep(1)
p=Path('eu_support.py');s=p.read_text(encoding='utf-8-sig')
s=s.replace('def scan(x):','''import threading
from functools import lru_cache
C1="https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com/"
def link(p):return (C1 if p.startswith("sentinel-2-c1") else oldhost)+p
def route(url,span=None):
 if url.startswith(oldhost+"sentinel-2-c1"):url=C1+url[len(oldhost):]
 return ec.get(url,span)
em.get=route
@lru_cache(None)
def monthpaths(tile,m):
 prefix=f'sentinel-s2-l2a-cogs/{int(tile[1:3])}/{tile[3]}/{tile[4:]}/2018/{m}/'
 xml=ec.get(oldhost+'?list-type=2&prefix='+prefix).decode()
 return re.findall(r'<Key>([^<]+/SCL.tif)</Key>',xml)+(Path('eu_run')/f'{tile}_{m}.txt').read_text().splitlines()
def scan(x):''')
s=s.replace("for m in months[k]:listing((tile,m))","").replace("(old/f'{tile}_{m}.txt').read_text().splitlines()","monthpaths(tile,m)").replace("   if np.isin(em.window(r,p),[4,5,6]).all():","   try:z=em.window(r,p)\n   except Exception:continue\n   if np.isin(z,[4,5,6]).all():").replace('scl=oldhost+p','scl=link(p)').replace('rec,oldhost+p','rec,link(p)').replace("if s}","if s and json.loads(s)[1]=='ok'}").replace('max_workers=20','max_workers=36').replace('ThreadPoolExecutor(20)','ThreadPoolExecutor(32)').replace("if json.loads(Path('state.json').read_text())['completed']:break","if json.loads(Path('state.json').read_text())['completed']:\n    Path('aux.done').write_text('ok');break")
s=s.replace("d=str(date(p));rec=cl.obs","d=str(date(p));rec=cl.obs")
Path('support2.py').write_text(s)
