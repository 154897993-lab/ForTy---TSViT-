from pathlib import Path
import sys,json,struct,urllib.request,hashlib
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P));from local_population_scan import ROOT,BASE
sys.path.insert(0,str(P/'training_494ebd3'));from record_io import example_type,masked_crc
import numpy as np
import requests,time
session=requests.Session()
def fetch(url,end):
 for i in range(5):
  try:
   with session.get(url,headers={'Range':f'bytes=0-{end}','Accept-Encoding':'identity'},timeout=(15,60)) as f:
    assert f.status_code==206 and f.headers.get('Content-Range','').startswith(f'bytes 0-{end}/')
    assert len(f.content)==end+1
    return f.content,f.headers.get('x-goog-generation')
  except Exception:
   if i==4:raise
   time.sleep(i+1)
checks=[]
for split in ['train','validation']:
 receipt=json.loads((ROOT/'pilot'/split/'00000.json').read_text(encoding='utf-8'));row=receipt['rows'][0]
 url=BASE+row['shard']
 header,_=fetch(url,11)
 assert len(header)==12;n=struct.unpack('<Q',header[:8])[0]
 raw,generation=fetch(url,n+15);assert generation==receipt['generation']
 assert len(raw)==n+16 and raw[:12]==header
 assert masked_crc(header[:8])==struct.unpack('<I',header[8:])[0] and masked_crc(raw[12:-4])==struct.unpack('<I',raw[-4:])[0]
 ex=example_type()();ex.ParseFromString(raw[12:-4]);features=ex.features.feature
 assert int(features['id'].int64_list.value[0])==row['sample_id']
 for k in ['lat','lon']:assert float(features[k].float_list.value[0])==row[k]
 y=np.asarray(features['segmentation_labels'].int64_list.value,np.int64)
 assert np.bincount(y,minlength=9).tolist()==[row['px_c'+str(c)] for c in range(9)]
 checks.append({'split':split,'sample_id':row['sample_id'],'whole_record_CRC_and_selected_metadata_match':True,'record_sha256':hashlib.sha256(raw).hexdigest(),'bytes_read_temporarily_in_memory':len(raw)})
(ROOT/'pilot_independent_verification.json').write_text(json.dumps({'status':'PASS','checks':checks,'test_accessed':False},indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','checks':checks}))
