"""Local train/validation-only TFRecord metadata scan using bounded HTTP ranges.
Does not read S2/SAR payloads or test objects. Payload CRC cannot be checked
without reading the full record: this limitation is explicit in receipts.
"""
from pathlib import Path
import sys,json,struct,time,csv,io,hashlib,concurrent.futures,urllib.request,math,argparse,os
import numpy as np
import requests
import urllib3
sys.path.insert(0,str(Path(__file__).parent/'training_494ebd3'))
from record_io import example_type,masked_crc
ROOT=Path(os.environ.get('RUAN_POPULATION_ROOT',r'G:\第一篇论文\19_本地正式冻结_20261117'))
BASE='https://storage.googleapis.com/forest_typology/forty_v1/1.0.0/'
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.part');q.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
class Remote:
 def __init__(self,url):self.url=url;self.cache=b'';self.start=0;self.generation=None;self.total=None;self.requests=0;self.bytes=0;self.session=requests.Session()
 def read(self,offset,n):
  if n>131072:raise ValueError('Refuse oversized metadata request')
  if self.start<=offset and offset+n<=self.start+len(self.cache):return self.cache[offset-self.start:offset-self.start+n]
  for trial in range(8):
   try:
    end=offset+max(n,1024)-1
    if self.total is not None:end=min(end,self.total-1)
    with self.session.get(self.url,headers={'Range':f'bytes={offset}-{end}','Accept-Encoding':'identity'},timeout=(15,30),stream=True) as f:
     cr=f.headers.get('Content-Range','');gen=f.headers.get('x-goog-generation')
     if f.status_code!=206 or not cr.startswith(f'bytes {offset}-{end}/'):raise ValueError('Exact range required')
     if self.generation is not None and gen!=self.generation:raise ValueError('Generation changed')
     self.generation=gen;self.total=int(cr.split('/')[-1]);b=f.raw.read(end-offset+2)
    if len(b)!=end-offset+1:raise ValueError('Short response')
    self.cache=b;self.start=offset;self.requests+=1;self.bytes+=len(b)
    return b[:n]
   except (requests.RequestException,urllib3.exceptions.HTTPError,TimeoutError,ConnectionError):
    self.session.close();self.session=requests.Session()
    if trial==7:raise
    time.sleep(min(trial+1,5))
 def varint(self,p):
  v=0
  for i in range(10):
   x=self.read(p+i,1)[0];v|=(x&127)<<(7*i)
   if x<128:return v,p+i+1
  raise ValueError('Bad varint')
def record(r,offset,split,shard,index):
 h=r.read(offset,12);n=struct.unpack('<Q',h[:8])[0]
 if masked_crc(h[:8])!=struct.unpack('<I',h[8:])[0] or not 0<n<16*1024*1024:raise ValueError('Invalid TFRecord header')
 p=offset+12;tag,p=r.varint(p);length,p=r.varint(p)
 if tag!=10 or p+length!=offset+12+n:raise ValueError('Unexpected Example layout')
 stop=p+length;values={};field_hashes={}
 while p<stop:
  tag,p=r.varint(p);length,p=r.varint(p);end=p+length
  if tag!=10 or end>stop:raise ValueError('Unexpected feature map')
  t,q=r.varint(p);kl,q=r.varint(q)
  if t!=10 or kl>100:raise ValueError('Invalid map key')
  name=r.read(q,kl).decode();q+=kl
  if name in ['id','lat','lon','segmentation_labels']:
   t,q=r.varint(q);vl,q=r.varint(q)
   if t!=18 or q+vl!=end:raise ValueError('Invalid Feature value')
   raw=r.read(q,vl);ex=example_type()();f=ex.features.feature[name];f.ParseFromString(raw)
   values[name]=list(f.int64_list.value) if f.WhichOneof('kind')=='int64_list' else list(f.float_list.value)
   field_hashes[name]=hashlib.sha256(raw).hexdigest()
  p=end
 if set(values)!={'id','lat','lon','segmentation_labels'}:raise ValueError('Missing selected fields')
 sid=int(values['id'][0]);lat=float(values['lat'][0]);lon=float(values['lon'][0]);y=np.asarray(values['segmentation_labels'],np.int64)
 if y.size!=16384 or y.min()<0 or y.max()>8 or not (-90<=lat<=90 and -180<=lon<=180):raise ValueError('Invalid source metadata')
 row={'sample_id':sid,'split':split,'shard':shard,'index_in_shard':index,'byte_offset':offset,'lat':lat,'lon':lon,'grid_id':f'{min(math.floor(lat),89)}:{min(math.floor(lon),179)}','label_feature_sha256':field_hashes['segmentation_labels']}
 row.update({'px_c'+str(c):int(v) for c,v in enumerate(np.bincount(y,minlength=9))})
 return row,offset+12+n+4
def scan(split,k,count,limit):
 if split not in ['train','validation']:raise ValueError('Sealed split')
 shard=f'forty_v1-{split}.tfrecord-{k:05d}-of-01024';r=Remote(BASE+shard);rows=[];offset=0;start=time.time()
 target=ROOT/('pilot' if limit else 'full')/split/(str(k).zfill(5)+'.json')
 expected=min(count,limit) if limit else count
 ownership=ROOT/'remote_ownership.json'
 if not limit and ownership.exists():
  spec=json.loads(ownership.read_text(encoding='utf-8'))
  ranges=spec.get('ranges',{}).get(split,[])
  if any(lo<=k<=hi for lo,hi in ranges):
   wait_start=time.time()
   while not target.exists():
    failure=ROOT/'remote_import_error.json'
    if failure.exists():raise RuntimeError('Remote import needs repair; preserve assigned ownership')
    if time.time()-wait_start>7200:raise RuntimeError('Remote shard pending for two hours; inspect sync status before reassignment')
    time.sleep(3)
   done=json.loads(target.read_text(encoding='utf-8'))
   if done['split']!=split or done['shard']!=shard or len(done['rows'])!=expected:raise ValueError('Imported remote shard mismatch')
   return done
 if target.exists():
  done=json.loads(target.read_text(encoding='utf-8'))
  if done['split']!=split or done['shard']!=shard or len(done['rows'])!=expected:raise ValueError('Completed shard scope/count mismatch')
  return done
 checkpoint=target.with_name(target.stem+'_checkpoint.partial')
 if checkpoint.exists():
  prior=json.loads(checkpoint.read_text(encoding='utf-8'))
  if prior['split']!=split or prior['shard']!=shard or prior['expected']!=expected:raise ValueError('Partial shard scope/count mismatch')
  r.read(0,12)
  if r.generation!=prior['generation']:raise ValueError('Source changed since partial checkpoint')
  rows=prior['rows'];offset=prior['next_offset']
 for i in range(len(rows),expected):
  row,offset=record(r,offset,split,shard,i);rows.append(row)
  save(target.with_name(target.stem+'_progress.json'),{'rows_done':len(rows),'expected':expected,'seconds':time.time()-start,'requests':r.requests,'bytes':r.bytes})
  if len(rows)%5==0 or len(rows)==expected:
   save(checkpoint,{'split':split,'shard':shard,'expected':expected,'generation':r.generation,'rows':rows,'next_offset':offset})
 if not limit and offset!=r.total:raise ValueError('Shard size/count do not match official metadata')
 out={'split':split,'shard':shard,'generation':r.generation,'rows':rows,'requests':r.requests,'downloaded_bytes':r.bytes,'elapsed_seconds':time.time()-start,'header_crc_checked':True,'whole_record_payload_crc_checked':False,'scope':'TLS generation-stable selected metadata fields only, not full-record integrity certification','test_accessed':False}
 save(target,out)
 if checkpoint.exists():checkpoint.unlink()
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
 save(ROOT/('pilot_execution_source.json' if a.pilot else 'full_execution_source.json'),{'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'root':str(ROOT),'pid':os.getpid(),'started_unix':time.time(),'official_test_accessed':False})
 info=ROOT/'dataset_info.json'
 if not info.exists():
  with urllib.request.urlopen(BASE+'dataset_info.json',timeout=25) as f:b=f.read(1048576)
  info.write_bytes(b)
 splits={s['name']:s for s in json.loads(info.read_bytes())['splits'] if s['name'] in ['train','validation']}
 jobs=[(s,k,int(n),2 if a.pilot else None) for s,v in splits.items() for k,n in enumerate(v['shardLengths']) if not a.pilot or k==0]
 start=time.time();results=[];failures=[]
 if not a.pilot:
  assert json.loads((ROOT/'pilot_independent_verification.json').read_text(encoding='utf-8'))['status']=='PASS'
 attempt_history=[]
 for split_work in ('train','validation'):
  pending=[j for j in jobs if j[0]==split_work]
  for round_no in range(1,5):
   failures=[];retry=[]
   with concurrent.futures.ThreadPoolExecutor(max_workers=2 if a.pilot else int(os.environ.get('RUAN_POPULATION_WORKERS','32'))) as pool:
    futures={pool.submit(scan,*j):j for j in pending}
    for f in concurrent.futures.as_completed(futures):
     try:v=f.result();results.append(v)
     except Exception as e:
      item={'split':futures[f][0],'shard_index':futures[f][1],'round':round_no,'error':repr(e)}
      failures.append(item);attempt_history.append(item)
      save(ROOT/'scan_failures.json',failures);save(ROOT/'scan_retry_history.json',attempt_history)
      if isinstance(e,(requests.RequestException,urllib3.exceptions.HTTPError,TimeoutError,ConnectionError)):retry.append(futures[f])
     save(ROOT/'scan_progress.json',{'stage':'pilot' if a.pilot else 'full_scan','active_split':split_work,'round':round_no,'shards_completed':len(results),'shards_expected':len(jobs),'failed_shards':len(failures),'rows_completed':sum(len(q['rows']) for q in results),'bytes_downloaded':sum(q['downloaded_bytes'] for q in results),'elapsed_seconds':time.time()-start,'official_test_accessed':False})
   if not failures:break
   if len(retry)!=len(failures) or round_no==4:break
   pending=retry
  if failures:raise RuntimeError('Split incomplete; preserve checkpoints and inspect failure history: '+split_work)
  if not a.pilot:
   from population_aggregate import aggregate
   aggregate(ROOT,split_only=split_work)
   save(ROOT/'scan_failures.json',[])
 if failures:raise RuntimeError('Some shards failed; completed shards preserved, resume same command after inspecting failure log')
 save(ROOT/('pilot_complete.json' if a.pilot else 'full_scan_complete.json'),{'status':'SELECTED_METADATA_SCAN_COMPLETE','shards':len(results),'samples':sum(len(q['rows']) for q in results),'elapsed_seconds':time.time()-start,'official_test_accessed':False})
 if not a.pilot:
  save(ROOT/'scan_failures.json',[])
  from population_aggregate import aggregate
  aggregate(ROOT)
if __name__=='__main__':main()
