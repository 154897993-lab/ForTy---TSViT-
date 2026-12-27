"""Compute train-valid G means with verified cached samples and changed NPZs."""
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
BANDS=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def recompute(manifest,index,prepared,cache_root,out):
 manifest=Path(manifest);index=Path(index);prepared=Path(prepared).resolve();cache_root=Path(cache_root);out=Path(out)
 proof=json.loads((cache_root/'completion.json').read_text())
 assert proof['samples']==3000 and proof['official_test_accessed'] is False
 cache_path=cache_root/'per_sample_valid_sums_counts.csv'
 assert sha(cache_path)==proof['outputs'][cache_path.name]
 cache_rows=rows(cache_path);cached={r['sample_id']:r for r in cache_rows}
 assert len(cache_rows)==len(cached)==3000
 selected=sorted([r for r in rows(manifest) if r['split']=='train'],key=lambda r:int(r['sample_id']))
 chosen={r['sample_id'] for r in selected}
 assert len(selected)==len(chosen)==3000
 entries=rows(index);idx={r['sample_id']:r for r in entries if r['split']=='train'}
 assert chosen<=set(idx) and len(idx)==sum(r['split']=='train' for r in entries)
 sums=np.zeros(10,np.float64);counts=np.zeros(10,np.int64);reused=[];read=[]
 for row in selected:
  sid=row['sample_id'];entry=idx[sid]
  assert entry['npz_path']=='train/'+sid+'.npz'
  old=cached.get(sid)
  if old is not None and old['npz_sha256']==entry['sha256']:
   s=np.array([float(old['sum_'+band]) for band in BANDS]);n=np.array([int(old['count_'+band]) for band in BANDS],np.int64)
   assert np.isfinite(s).all() and ((n>=0)&(n<=65536)).all();reused.append(sid)
  else:
   p=(prepared/entry['npz_path']).resolve();assert p.is_relative_to(prepared) and sha(p)==entry['sha256']
   with np.load(p,allow_pickle=False) as z:
    assert str(z['split'])=='train' and int(z['sample_id'])==int(sid)
    assert str(z['unit'])=='reflectance' and int(z['scale_applied'])==10000
    x=z['s2'];mask=z['valid_mask'];assert x.shape==mask.shape==(4,128,128,10)
    assert np.isfinite(x).all() and np.isin(mask,[0,1]).all()
    m=mask.astype(bool);s=np.where(m,x,0).reshape(-1,10).sum(0,dtype=np.float64);n=m.reshape(-1,10).sum(0,dtype=np.int64)
   read.append(sid)
  sums+=s;counts+=n
 assert (counts>0).all()
 value=dict(version='g-fill-stats-v1.0',bands=BANDS,mean=(sums/counts).tolist(),sample_count=3000,
  pixel_count=3000*65536,valid_pixel_counts_per_band=counts.tolist(),sums_per_band=sums.tolist(),
  manifest_sha256=sha(manifest),index_sha256=sha(index),split='train',source='current_training_manifest_only',
  train_ids_sha256=hashlib.sha256('\n'.join(sorted(chosen)).encode()).hexdigest(),
  definition='original valid_mask true optical pixels; semantic unknown retained; reflectance; train only',
  reused_samples=len(reused),newly_read_samples=len(read),newly_read_ids=read,
  excluded_baseline_ids=sorted(set(cached)-chosen),cache_proof_sha256=sha(cache_root/'completion.json'),
  physical_files_for_cached_samples_rechecked=False,
  cache_reuse_condition='NPZ hashes in new accepted index must match immutable per-sample cache; final physical data audit is a separate gate',
  frozen=False,P2_allowed=False)
 if out.exists():raise FileExistsError('Use a new statistics output')
 out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 return value
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--index',required=True)
 p.add_argument('--prepared',required=True);p.add_argument('--cache-root',required=True);p.add_argument('--out',required=True)
 a=p.parse_args();v=recompute(a.manifest,a.index,a.prepared,a.cache_root,a.out)
 print(json.dumps(dict(reused_samples=v['reused_samples'],newly_read_samples=v['newly_read_samples'],output=a.out)))
