from pathlib import Path
import os,signal,time
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if p.read_bytes().split(b'\0')[:3]==[b'python3',b'-u',b'eu_legacy.py'] and (p.parent/'cwd').resolve()==Path.cwd():os.kill(int(p.parent.name),signal.SIGTERM)
 except OSError:pass
time.sleep(1)
p=Path('eu_match.py');s=p.read_text()
s=s.replace("parts.append(np.cumsum(np.frombuffer(zlib.decompress(comp),dtype='uint8').reshape(512,512),axis=1,dtype=np.uint8))","""block=zlib.decompress(comp)
   dtype='<u2' if len(block)==524288 else 'u1'
   decoded=np.cumsum(np.frombuffer(block,dtype=dtype).reshape(512,512),axis=1,dtype=dtype)
   assert decoded.max()<=11
   parts.append(decoded.astype('uint8'))""")
p.write_text(s)
import csv
for n in ['progress','pairs']:
 f=Path('legacy/'+n+'.csv')
 if not f.with_suffix('.bak').exists():
  f.rename(f.with_suffix('.bak'));f.write_text(f.with_suffix('.bak').read_text().splitlines()[0]+'\n')
