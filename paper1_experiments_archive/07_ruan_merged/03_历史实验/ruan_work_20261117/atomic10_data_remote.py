"""Apply exactly the conditionally approved block in an isolated review dataset."""
from pathlib import Path
import sys,json,csv,os,hashlib,concurrent.futures,time,threading,requests
import numpy as np
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1')
OLD=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116/02_candidate_data')
sys.path.insert(0,str(ROOT/'code'));import data_job as d
d.ROOT=ROOT;d.INPUT=ROOT/'inputs';d.PREP=ROOT/'prepared';d.RAW=ROOT/'source_records';d.REPORT=ROOT/'audit'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 started=time.time();d.PREP.mkdir(exist_ok=True);d.REPORT.mkdir(exist_ok=True)
 for split in ['train','validation']:(d.PREP/split).mkdir(exist_ok=True)
 checks=json.loads((ROOT/'inputs/source_checksums.json').read_text())
 for rel,digest in checks.items():assert sha(ROOT/rel)==digest
 before=d.rows(ROOT/'inputs/candidate_manifest_3500.csv');selected=d.rows(ROOT/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv')
 proposal=json.loads((ROOT/'inputs/approved_fixed_atomic10_proposal.json').read_text())
 added=set(map(str,proposal['added_ids']));removed=set(map(str,proposal['removed_ids']))
 oldids={(r['split'],r['sample_id']) for r in before};newids={(r['split'],r['sample_id']) for r in selected}
 assert len(selected)==len(newids)==3500 and newids-oldids=={('train',v) for v in added} and oldids-newids=={('train',v) for v in removed}
 assert [r for r in selected if r['split']=='validation']==[r for r in before if r['split']=='validation']
 reference={(r['split'],r['sample_id']):r for r in d.rows(ROOT/'inputs/sample_statistics.csv')}
 for r in d.rows(ROOT/'inputs/new10_source_rows.csv'):reference[('train',r['sample_id'])]=r
 index={(r['split'],r['sample_id']):r for r in d.rows(OLD/'prepared/index.csv')}
 # Preserve all original files; 3490 unchanged samples are immutable hardlinks or copies in the new tree.
 import shutil
 for row in selected:
  key=(row['split'],row['sample_id'])
  if row['sample_id'] in added:continue
  src=OLD/'prepared'/index[key]['npz_path'];dst=d.PREP/row['split']/(row['sample_id']+'.npz')
  assert sha(src)==index[key]['sha256']
  if dst.exists():
   assert sha(dst)==index[key]['sha256'];continue
  try:os.link(src,dst)
  except OSError:shutil.copy2(src,dst)
 generations={r['shard']:r['generation'] for r in d.rows(ROOT/'inputs/train_source_shards.csv')}
 transfer_pool=concurrent.futures.ThreadPoolExecutor(max_workers=32)
 sessions=threading.local()
 def piece(job):
  url,start,end=job
  for attempt in range(5):
   try:
    if not hasattr(sessions,'client'):sessions.client=requests.Session()
    with sessions.client.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},timeout=(8,20)) as response:
     response.raise_for_status();data=response.content;cr=response.headers.get('Content-Range','')
     assert response.status_code==206 and cr.startswith(f'bytes {start}-{end}/') and len(data)==end-start+1
     gen=response.headers.get('x-goog-generation');assert gen==generations[url.rsplit('/',1)[-1]]
     return data,dict(content_range=cr,generation=gen,etag=response.headers.get('ETag'))
   except requests.RequestException:
    if hasattr(sessions,'client'):sessions.client.close();del sessions.client
    if attempt==4:raise
    time.sleep(min(attempt+1,3))
 def pinned_get(url,start,end):
  assert '/forty_v1-train.tfrecord-' in url
  jobs=[(url,p,min(p+131071,end)) for p in range(start,end+1,131072)]
  parts=list(transfer_pool.map(piece,jobs));raw=b''.join(item[0] for item in parts)
  assert len(raw)==end-start+1
  meta=parts[0][1].copy();total=meta['content_range'].split('/')[-1]
  meta.update(content_range=f'bytes {start}-{end}/{total}',range_segments=len(parts),transport='bounded128KiB_ranges_32workers')
  return raw,meta
 d.get_range=pinned_get
 newrows=[r for r in selected if r['sample_id'] in added]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(lambda row:d.recover_one(row,None),newrows):print(json.dumps(result),flush=True)
 transfer_pool.shutdown(wait=True)
 actual=[];newindex=[];receipts=[];removed_checks=[];sums=np.zeros(10,np.float64);counts=np.zeros(10,np.int64)
 for row in before:
  if row['sample_id'] not in removed:continue
  src=OLD/'prepared'/index[('train',row['sample_id'])]['npz_path']
  x,y,m,c=d.validate_arrays(src,row,None);assert c.tolist()==[int(reference[('train',row['sample_id'])]['px_c'+str(k)]) for k in range(9)]
  removed_checks.append(dict(**row,npz_sha256=sha(src),old_file_preserved=True))
 for i,row in enumerate(selected):
  p=d.PREP/row['split']/(row['sample_id']+'.npz');x,y,m,c=d.validate_arrays(p,row,None)
  ref=reference[(row['split'],row['sample_id'])]
  assert c.tolist()==[int(ref['px_c'+str(k)]) for k in range(9)]
  digest=sha(p);record={**row,'npz_path':str(p.relative_to(d.PREP)),'sha256':digest,
   'optical_sha256':hashlib.sha256(x.tobytes()).hexdigest(),'label_sha256':hashlib.sha256(y.tobytes()).hexdigest()}
  record.update({'px_c'+str(k):int(c[k]) for k in range(9)});actual.append(record)
  newindex.append({k:record[k] for k in ['sample_id','split','npz_path','sha256']})
  if row['split']=='train':
   sums+=np.where(m.astype(bool),x,0).reshape(-1,10).sum(0,dtype=np.float64);counts+=m.reshape(-1,10).sum(0,dtype=np.int64)
  if row['sample_id'] in added:
   path=d.RAW/'receipts/train'/(row['sample_id']+'.json');meta=json.loads(path.read_text())
   raw=(d.RAW/'train'/(row['sample_id']+'.tfrecord')).read_bytes();xx,yy,mm=d.decode(raw,row)
   assert np.array_equal(xx,x) and np.array_equal(yy,y) and np.array_equal(mm,m)
   meta.update(reference_statistics_verified=True,raw_to_prepared_arrays_exact=True)
   d.jsave(path,meta);receipts.append(meta)
  if (i+1)%500==0:print(json.dumps(dict(stage='physical_audit',samples=i+1,expected=3500)),flush=True)
 assert (counts>0).all()
 d.csvsave(d.PREP/'index.csv',newindex);d.csvsave(d.REPORT/'sample_statistics.csv',actual)
 d.csvsave(d.REPORT/'removed10_source_and_file_checks.csv',removed_checks)
 manifest=ROOT/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv'
 d.jsave(d.REPORT/'g_fill_stats_atomic10_train3000_valid_only.json',dict(version='g-fill-stats-v1.0',
  bands=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'],mean=(sums/counts).tolist(),sample_count=3000,
  pixel_count=3000*65536,valid_pixel_counts_per_band=counts.tolist(),sums_per_band=sums.tolist(),split='train',
  source='current_training_manifest_only',manifest_sha256=sha(manifest),index_sha256=sha(d.PREP/'index.csv'),
  train_ids_sha256=hashlib.sha256('\n'.join(sorted(r['sample_id'] for r in selected if r['split']=='train')).encode()).hexdigest(),
  definition='original valid optical pixels; semantic unknown retained; reflectance; train only',
  purpose='approved atomic block data review only; pending external replay and joint pre3000 freeze'))
 d.jsave(d.REPORT/'new10_crc_and_source_receipts.json',receipts)
 duplicates={}
 for r in actual:duplicates.setdefault(r['optical_sha256'],[]).append((r['split'],r['sample_id']))
 cross=[v for v in duplicates.values() if len({r[0] for r in v})>1]
 proof=dict(status='ATOMIC10_PHYSICAL_DATA_REVIEW_PASS_NOT_FORMAL_FREEZE',train_samples=3000,validation_samples=500,
  total_samples=3500,new_train_records=10,new10_full_payload_crc=True,new10_raw_prepared_arrays_exact=True,
  unchanged_files_verified=3490,removed_files_preserved=10,cross_split_duplicate_optical_groups=cross,
  formal_freeze=False,P2_allowed=False,official_test_accessed=False,elapsed_seconds=time.time()-started,
  manifest_sha256=sha(manifest),index_sha256=sha(d.PREP/'index.csv'),prepared_root=str(d.PREP),
  physical_statistics_sha256=sha(d.REPORT/'sample_statistics.csv'),
  G_stats_sha256=sha(d.REPORT/'g_fill_stats_atomic10_train3000_valid_only.json'))
 d.jsave(d.REPORT/'completion.json',proof);print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
