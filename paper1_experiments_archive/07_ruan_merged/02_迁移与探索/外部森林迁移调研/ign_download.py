import json,subprocess,hashlib,concurrent.futures,pathlib
def dl(f):
 a=f['assets']['scl']; p=pathlib.Path('ign_pairs/'+f['id']+'.tif')
 if not p.exists(): subprocess.run(['curl.exe','-fsS','--retry','2','--max-time','35',a['href'],'-o',str(p)])
 print(p,p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==a['file:checksum'][4:],flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(dl,[f for f in json.load(open('ign_pairs/catalog.json'))['features'] if '30TXP' in f['id']]))
