from pathlib import Path
import urllib.request,json,concurrent.futures,hashlib
p=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_execution_20261117/population_sources');p.mkdir(exist_ok=True)
urls={'dataset_info':'https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/dataset_info.json','features':'https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/features.json','metadata':'https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/metadata.json','small_objects':'https://storage.googleapis.com/storage/v1/b/forest_typology/o?prefix=forty_v1/1.0.0/&maxResults=10&fields=items(name,size),nextPageToken'}
def fetch(item):
 k,url=item
 try:
  with urllib.request.urlopen(url,timeout=15) as f:b=f.read(1048577)
  if len(b)>1048576:raise ValueError('Refuse large object in metadata probe')
  (p/(k+'.json')).write_bytes(b)
  value=json.loads(b)
  return {'name':k,'url':url,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'top_keys':list(value)[:15] if isinstance(value,dict) else None}
 except Exception as e:return {'name':k,'url':url,'error':repr(e)}
out=list(concurrent.futures.ThreadPoolExecutor(max_workers=4).map(fetch,urls.items()))
(p/'probe_receipt.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
