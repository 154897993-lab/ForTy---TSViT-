from pathlib import Path
import json,hashlib,csv
BASE=Path('/root/autodl-tmp/paper1_forty_unet')
def gitblob(p):
 b=p.read_bytes().replace(b'\r\n',b'\n');return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
paths={'historical':BASE/'code/gaohui_unet_pilot/train.py','S1':BASE/'ruan_delivery_20261117/training_494ebd3/train.py'}
out={'source_identity':{name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),git_blob_sha1_raw=hashlib.sha1(b'blob '+str(len(p.read_bytes())).encode()+b'\0'+p.read_bytes()).hexdigest(),git_blob_sha1_LF=gitblob(p),
 GErase_in_train_source='GErase' in p.read_text()) for name,p in paths.items()}}
case=BASE/'review/D_b8_t4_control_20261117_v1'
out['D_case_exists']=case.is_dir()
if case.is_dir():
 out['D_files']=[str(p.relative_to(case)) for p in case.iterdir() if p.is_file()]
 for name in ['handoff_checkpoints.json','files_sha256.json','thread_equivalence.json','configuration_difference.json','environment.json','execution_result.json']:
  p=case/name
  if p.exists():
   v=json.loads(p.read_text());out[name]=v if name!='files_sha256.json' else dict(type=type(v).__name__,sample=list(v.items())[:3] if isinstance(v,dict) else v[:3],len=len(v))
new=BASE/'data_preparation/ruan_atomic10_review_20261117_v1'
with (new/'inputs/new10_source_rows.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
def varint(b,p):
 value=0
 for i in range(10):
  x=b[p];p+=1;value|=(x&127)<<(i*7)
  if not x&128:return value,p
 raise ValueError('bad varint')
checks=[]
for row in rows:
 b=(new/'source_records/train'/(row['sample_id']+'.tfrecord')).read_bytes();p=12
 tag,p=varint(b,p);n,p=varint(b,p);assert tag==10;end=p+n;found=None
 while p<end:
  tag,p=varint(b,p);n,p=varint(b,p);stop=p+n;assert tag==10
  t,q=varint(b,p);length,q=varint(b,q);assert t==10
  key=b[q:q+length].decode();q+=length;t,q=varint(b,q);length,q=varint(b,q);assert t==18 and q+length==stop
  if key=='segmentation_labels':found=hashlib.sha256(b[q:q+length]).hexdigest()
  p=stop
 assert found==row['label_feature_sha256']
 checks.append(dict(sample_id=row['sample_id'],source_shard=row['shard'],label_feature_sha256=found,expected=row['label_feature_sha256'],pass_exact=True))
target=BASE/'ruan_delivery_20261117/new_handoff_review_v1';target.mkdir(exist_ok=True)
(target/'new10_label_feature_sha256.json').write_text(json.dumps(dict(status='ALL10_EXACT_FEATURE_BYTES_HASH_MATCH',records=checks),indent=2))
out['new10_label_feature_sha256']=dict(status='ALL10_EXACT_FEATURE_BYTES_HASH_MATCH',records=checks)
(target/'new_handoff_probe.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
