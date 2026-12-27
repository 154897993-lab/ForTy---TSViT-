"""Train-only original valid optical statistics; no model or augmentation."""
from pathlib import Path
import csv,json,hashlib,time,os
import numpy as np
BASE=Path('/root/autodl-tmp/paper1_forty_unet')
JOB=BASE/'data_preparation/ruan_p2_candidate_20261116'
PREP=JOB/'02_candidate_data/prepared'
MANIFEST=JOB/'02_candidate_data/candidate_manifest_3500.csv'
OUT=BASE/'ruan_delivery_20261117/freeze_unblocked_20261117_v1/g_valid_reference'
EXPECTED_MANIFEST='1b733e69c165bdf32217c00a78ba9022e8b60d17801cd85569f2d1c48eb8876f'
EXPECTED_INDEX='36ffe23c877e3835d64a019bb4a695c8852ce9f821965bda6c7d0ae9d80a6b8a'
BANDS=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(name,value):
 p=OUT/name;q=p.with_suffix(p.suffix+'.part')
 q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');q.replace(p)
def summarize(x,mask):
 if x.shape!=(4,128,128,10) or mask.shape!=x.shape or not np.isfinite(x).all() or not np.isin(mask,[0,1]).all():
  raise ValueError('Invalid optical array or original validity mask')
 valid=mask.astype(bool)
 return np.where(valid,x,0).reshape(-1,10).sum(0,dtype=np.float64),valid.reshape(-1,10).sum(0,dtype=np.int64)
def main():
 if OUT.exists():raise FileExistsError('Preserve previous run')
 OUT.mkdir(parents=True)
 assert sha(MANIFEST)==EXPECTED_MANIFEST and sha(PREP/'index.csv')==EXPECTED_INDEX
 selected=sorted([r for r in read(MANIFEST) if r['split']=='train'],key=lambda r:int(r['sample_id']))
 assert len(selected)==3000 and len({r['sample_id'] for r in selected})==3000
 index={r['sample_id']:r for r in read(PREP/'index.csv') if r['split']=='train'}
 assert set(index)=={r['sample_id'] for r in selected}
 # Meaningful checks for validity exclusion and retention independent of semantic labels.
 x=np.ones((4,128,128,10),np.float32);mask=np.ones_like(x,dtype=np.uint8);x[0,0,0,:]=100;mask[0,0,0,:]=0
 a,b=summarize(x,mask);assert np.array_equal(a,b) and np.all(b==65535)
 mask[:]=0;a,b=summarize(x,mask);assert not a.any() and not b.any()
 total=np.zeros(10,np.float64);counts=np.zeros(10,np.int64);all_total=np.zeros(10,np.float64)
 cache=[];started=time.time()
 for i,row in enumerate(selected):
  sid=row['sample_id'];p=PREP/'train'/(sid+'.npz');expected=index[sid]
  assert expected['npz_path']=='train/'+sid+'.npz' and sha(p)==expected['sha256']
  with np.load(p,allow_pickle=False) as z:
   assert str(z['split'])=='train' and int(z['sample_id'])==int(sid)
   assert str(z['unit'])=='reflectance' and int(z['scale_applied'])==10000
   x=z['s2'];mask=z['valid_mask'];s,n=summarize(x,mask)
   # No label array is used: semantic unknown pixels remain eligible.
   all_total+=x.reshape(-1,10).sum(0,dtype=np.float64)
  total+=s;counts+=n
  item=dict(sample_id=sid,split='train',npz_sha256=expected['sha256'])
  item.update({'sum_'+BANDS[k]:float(s[k]) for k in range(10)})
  item.update({'count_'+BANDS[k]:int(n[k]) for k in range(10)})
  cache.append(item)
  if (i+1)%100==0:save('progress.json',dict(stage='READING_CURRENT_TRAIN_ONLY',samples=i+1,expected=3000,elapsed=time.time()-started,official_test_accessed=False))
 assert (counts>0).all()
 with (OUT/'per_sample_valid_sums_counts.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(cache[0]));w.writeheader();w.writerows(cache)
 means=total/counts
 save('g_fill_stats_candidate3000_recomputed_valid_only.json',dict(version='g-fill-stats-v1.0',bands=BANDS,
  mean=means.tolist(),sample_count=3000,pixel_count=3000*4*128*128,valid_pixel_counts_per_band=counts.tolist(),
  sums_per_band=total.tolist(),source='current_training_manifest_only',manifest_sha256=sha(MANIFEST),split='train',
  train_ids_sha256=hashlib.sha256('\n'.join(sorted(r['sample_id'] for r in selected)).encode()).hexdigest(),
  definition='original valid_mask true optical pixels only; semantic unknown retained; reflectance; train only',
  purpose='existing candidate reference/cache only; not final manifest or P2 authorization'))
 save('scope_difference_diagnostic.json',dict(valid_only_means=means.tolist(),
  all_optical_means=(all_total/(3000*65536)).tolist(),valid_counts=counts.tolist(),
  all_pixel_counts_per_band=3000*65536,official_test_accessed=False,model_metrics_read=False))
 checks={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='progress.json'}
 save('completion.json',dict(status='CANDIDATE_TRAIN3000_VALID_OPTICAL_REFERENCE_RECOMPUTED',samples=3000,
  source_manifest_sha256=sha(MANIFEST),index_sha256=sha(PREP/'index.csv'),outputs=checks,
  elapsed_seconds=time.time()-started,official_test_accessed=False,validation_images_read=False,
  final_data_frozen=False,P2_allowed=False,incremental_update='Subtract removed sums/counts and add new sample sums/counts; validate new manifest/index and rebind hashes before final use'))
 print(json.dumps(dict(status='COMPLETE',directory=str(OUT),samples=3000,elapsed=time.time()-started)))
if __name__=='__main__':main()
