from pathlib import Path
import launch_flair_long100 as m,hashlib,zipfile,concurrent.futures as cf,subprocess
out=Path('../给高辉_ForTy160k_DualSup13-15')
out.mkdir(exist_ok=True)
hashes=['5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2','5ce24cfed2bb145b41be72d58cc6c3b70cf8cb63d1046f731682f7718816d3b0','6718816da097b0ef3218b9824154cef691c078d5359e261c5151ebd9f7e5041b']
orig=m.hosts.subprocess.run
def longer(*a,**kw):
 kw['timeout']=300
 return orig(*a,**kw)
m.hosts.subprocess.run=longer
def fetch(s):
 p=out/f'DualSup{s}/best.pt'
 p.parent.mkdir(exist_ok=True)
 for k in range(6):
  if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==hashes[s-13]:return
  i=k%2 if s==13 else int(s==14)
  try:
   b=m.hosts.ssh(i,f'cat ~/paper1-forty*/train/DualSup{s}/best.pt')
   assert hashlib.sha256(b).hexdigest()==hashes[s-13],len(b)
   q=p.with_suffix('.part');q.write_bytes(b);q.replace(p);print(s,len(b),'OK',flush=True);return
  except Exception as e:print(s,type(e),getattr(e,'stderr',None),flush=True)
 raise RuntimeError(s)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,[13,14,15]))
t=out/'SHA256SUMS.txt'
t.write_text(''.join(f'{v}  DualSup{i}/best.pt\n' for i,v in enumerate(hashes,13)),encoding='ascii')
z=out.with_suffix('.zip')
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as f:
 for p in [t,*sorted(out.glob('*/best.pt'))]:f.write(p,p.relative_to(out))
with zipfile.ZipFile(z) as f:
 assert not f.testzip()
 for i,v in enumerate(hashes,13):assert hashlib.sha256(f.read(f'DualSup{i}/best.pt')).hexdigest()==v
print(z.resolve(),z.stat().st_size)

