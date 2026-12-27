import json,io,csv,hashlib,concurrent.futures
from eu_cloud import s3,bucket,prefix
from pathlib import Path
import numpy as np
import urllib.request
def readrow(a):
 x,d,rec,url=a
 data=s3.get_object(Bucket=bucket,Key=prefix+'aux/'+rec[0])['Body'].read()
 assert hashlib.sha256(data).hexdigest()==rec[2]
 with np.load(io.BytesIO(data)) as f:
  assert str(f['date'])==d and str(f['source'])==url and np.isin(f['scl'],[4,5,6]).all()
  if 'sentinel-cogs' in url:
   with urllib.request.urlopen(url.replace('SCL.tif','tileinfo_metadata.json'),timeout=10) as req:prod=json.load(req)['productName']
  else:prod='C1'
  return prod[:34],round(float(f['dn'][0].mean()))
rows=[(x,d,rec,url) for x,s,m,*_ in map(json.loads,open('aux.jsonl')) if s=='ok' for d,rec,url in m.values()]
print(len(rows))
with concurrent.futures.ThreadPoolExecutor(8) as pool:print(list(pool.map(readrow,rows[:10])))
