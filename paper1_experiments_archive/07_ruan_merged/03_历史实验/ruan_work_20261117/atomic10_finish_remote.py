from pathlib import Path
import sys,json,hashlib,csv,tarfile,platform,importlib.metadata
import numpy as np
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1')
S1=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_494ebd3')
PREP=ROOT/'prepared';AUDIT=ROOT/'audit';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 proof=json.loads((AUDIT/'completion.json').read_text());assert proof['total_samples']==3500 and proof['new10_full_payload_crc']
 (AUDIT/'runtime_versions.json').write_text(json.dumps(dict(python=platform.python_version(),
  packages={name:importlib.metadata.version(name) for name in ['numpy','protobuf','google-crc32c','requests','torch']}),indent=2))
 manifest=ROOT/'inputs/atomic10_candidate_manifest_3500_FOR_REVIEW.csv'
 sys.path.insert(0,str(S1));from data import ForTyDataset,read_manifest
 rows=read_manifest(manifest);all_counts={};samples={}
 for split,expected in [('train',3000),('validation',500)]:
  data=ForTyDataset(rows,PREP,split,storage='prepared',divisor=1.0,cache=False,index_sha256=sha(PREP/'index.csv'))
  counts=np.zeros(9,np.int64)
  for i in range(len(data)):
   record=data[i];counts+=np.bincount(record['label'].numpy().ravel(),minlength=9)
  assert len(data)==expected;all_counts[split]=counts.tolist();samples[split]=len(data)
  print(json.dumps(dict(stage='gaohui_loader_readonly',split=split,samples=len(data))),flush=True)
 statistics=read(AUDIT/'sample_statistics.csv')
 for split in samples:assert all_counts[split]==[sum(int(r['px_c'+str(c)]) for r in statistics if r['split']==split) for c in range(9)]
 (AUDIT/'gaohui_loader_readonly_acceptance.json').write_text(json.dumps(dict(status='ALL3500_CURRENT_GAOHUI_LOADER_READ_PASS',
  samples=samples,class_pixels_raw_0_to_8=all_counts,manifest_sha256=sha(manifest),index_sha256=sha(PREP/'index.csv'),
  source_files={name:sha(S1/name) for name in ['data.py','record_io.py','forty_adapter.py']},
  training_started=False,official_test_accessed=False,P2_allowed=False),indent=2))
 sys.path.insert(0,'/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1')
 from g_valid_incremental import recompute
 cache='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/freeze_unblocked_20261117_v1/g_valid_reference'
 target=AUDIT/'G_incremental_crosscheck.json'
 if target.exists():raise FileExistsError('Preserve previous G replay')
 v=recompute(manifest,PREP/'index.csv',PREP,cache,target)
 full=json.loads((AUDIT/'g_fill_stats_atomic10_train3000_valid_only.json').read_text())
 diff=max(abs(a-b) for a,b in zip(v['mean'],full['mean']))
 assert diff<1e-12 and full['valid_pixel_counts_per_band']==v['valid_pixel_counts_per_band']
 assert v['reused_samples']==2990 and v['newly_read_samples']==10
 (AUDIT/'G_two_methods_acceptance.json').write_text(json.dumps(dict(status='FULL_TRAIN3000_AND_INCREMENTAL2990_PLUS10_MATCH',
  mean_max_difference=diff,valid_counts_exact=True,manifest_sha256=sha(manifest),P2_allowed=False),indent=2))
 files=list(AUDIT.rglob('*'))+[PREP/'index.csv']+list((ROOT/'source_records/receipts/train').glob('*.json'))+list((ROOT/'code').glob('*.py'))
 files=[p for p in files if p.is_file()]
 checks={p.relative_to(ROOT).as_posix():sha(p) for p in files}
 (ROOT/'audit_bundle_sha256.json').write_text(json.dumps(checks,indent=2))
 archive=ROOT/'atomic10_audit_artifacts.tar'
 with tarfile.open(archive,'w') as t:
  for p in files+[ROOT/'audit_bundle_sha256.json']:t.add(p,arcname=p.relative_to(ROOT).as_posix())
 print(json.dumps(dict(archive=str(archive),sha256=sha(archive),G_difference=diff,loader_pass=True,formal_freeze=False)))
if __name__=='__main__':main()
