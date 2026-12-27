import time,json,urllib.request,requests
url='https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/forty_v1-train.tfrecord-00449-of-01024'
for size in [12,131072]:
 start=time.time()
 try:
  with requests.get(url,headers={'Range':f'bytes=0-{size-1}','Accept-Encoding':'identity'},timeout=(5,10)) as r:
   print(json.dumps(dict(bytes=len(r.content),status=r.status_code,range=r.headers.get('Content-Range'),seconds=time.time()-start)),flush=True)
 except Exception as e:print(json.dumps(dict(error=repr(e),seconds=time.time()-start)),flush=True)
