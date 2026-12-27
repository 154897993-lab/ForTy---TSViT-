import urllib.request,struct,json
url='https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/forty_v1-train.tfrecord-00226-of-01024'
try:
    req=urllib.request.Request(url,headers={'Range':'bytes=0-11','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=20) as r:
        raw=r.read(13)
        print(json.dumps({'status':r.status,'content_range':r.headers.get('Content-Range'),'bytes':len(raw),'record_length':struct.unpack('<Q',raw[:8])[0] if len(raw)==12 else None}))
except Exception as e:
    print(json.dumps({'error':repr(e)}))
