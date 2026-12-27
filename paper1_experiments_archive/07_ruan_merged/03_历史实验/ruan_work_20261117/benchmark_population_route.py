"""Read-only matched selected-field benchmark. No test access or experiment launch."""
from pathlib import Path
import sys,time,json

HERE=Path(__file__).resolve().parent
BENCH=r'''
import sys,time,json,requests
sys.path.insert(0,TRAINING_SOURCE)
scope={'__name__':'population_benchmark_import','__file__':SCANNER_FILE}
exec(SCANNER_SOURCE,scope)
Base=scope['Remote']
class Bounded(Base):
 def read(self,offset,n):
  if n>131072:raise ValueError('Unexpected metadata size')
  if self.start<=offset and offset+n<=self.start+len(self.cache):return self.cache[offset-self.start:offset-self.start+n]
  end=offset+max(n,1024)-1
  if self.total is not None:end=min(end,self.total-1)
  with self.session.get(self.url,headers={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'},timeout=(5,10),stream=True) as f:
   cr=f.headers.get('Content-Range','');generation=f.headers.get('x-goog-generation')
   if f.status_code!=206 or not cr.startswith(f'bytes {offset}-{end}/'):raise ValueError('Range mismatch')
   if self.generation is not None and generation!=self.generation:raise ValueError('Generation changed')
   self.generation=generation;self.total=int(cr.split('/')[-1]);data=f.raw.read(end-offset+2)
  if len(data)!=end-offset+1:raise ValueError('Length mismatch')
  self.cache=data;self.start=offset;self.bytes+=len(data);self.requests+=1
  return data[:n]
start=time.perf_counter();rows=[]
reader=Bounded(scope['BASE']+'forty_v1-train.tfrecord-00000-of-01024')
try:
 offset=0
 for i in range(2):
  row,offset=scope['record'](reader,offset,'train','forty_v1-train.tfrecord-00000-of-01024',i)
  rows.append({'id':row['sample_id'],'label_feature_sha256':row['label_feature_sha256']})
 print(json.dumps({'location':LOCATION,'status':'PASS','seconds':time.perf_counter()-start,'requests':reader.requests,'bytes':reader.bytes,'generation':reader.generation,'rows':rows,'official_test_accessed':False}))
except Exception as exc:
 print(json.dumps({'location':LOCATION,'status':'NETWORK_READ_FAILED','seconds':time.perf_counter()-start,'requests':reader.requests,'completed_rows':len(rows),'error':repr(exc),'official_test_accessed':False}))
'''

source=(HERE/'local_population_scan.py').read_text(encoding='utf-8')
where=sys.argv[1]
if where=='local':
    exec(BENCH,{'TRAINING_SOURCE':str(HERE/'training_494ebd3'),'SCANNER_FILE':str(HERE/'local_population_scan.py'),'SCANNER_SOURCE':source,'LOCATION':'local'})
elif where=='server':
    sys.path.insert(0,str(HERE.parent/'server_data_17128'))
    from server_access import run
    remote='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117'
    code='TRAINING_SOURCE='+repr(remote+'/training_494ebd3')+'\nSCANNER_FILE='+repr(remote+'/local_population_scan.py')+'\nSCANNER_SOURCE='+repr(source)+'\nLOCATION="server"\n'+BENCH
    r=run('/root/miniconda3/bin/python -',code.encode('utf-8'),False)
    sys.stdout.buffer.write(r.stdout);sys.stderr.buffer.write(r.stderr)
    if r.returncode:raise SystemExit(r.returncode)
