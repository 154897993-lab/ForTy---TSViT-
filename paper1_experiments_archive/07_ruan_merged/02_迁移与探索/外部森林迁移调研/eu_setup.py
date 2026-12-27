import zipfile,pathlib
z=zipfile.ZipFile('eu18.zip.ready');assert z.testzip() is None;z.extractall()
p=pathlib.Path('eu_catalog.py')
p.write_text(p.read_text(encoding='utf-8-sig').replace('from pip._vendor import urllib3','import urllib3').replace("urllib3.ProxyManager(urllib.request.getproxies()['https'],","urllib3.PoolManager("))
p=pathlib.Path('eu_labels.py')
p.write_text(p.read_text(encoding='utf-8-sig').replace('curl.exe','curl'))
p=pathlib.Path('eu_match.py')
p.write_text(p.read_text(encoding='utf-8-sig').replace("f.write_bytes(buf)","f.with_suffix('.'+str(threading.get_ident())+'.tmp').write_bytes(buf);f.with_suffix('.'+str(threading.get_ident())+'.tmp').replace(f)"))
p=pathlib.Path('eu_run/alternate.csv');import csv
with p.open() as f:rr=list(csv.reader(f))
with p.open('w',newline='') as f:csv.writer(f).writerows([r for r in rr if r[4]!='error'])
p=pathlib.Path('eu_resume.py');p.write_text(p.read_text(encoding='utf-8-sig').replace('+.22','+.23'))
