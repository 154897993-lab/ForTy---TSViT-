from pathlib import Path
import json,hashlib,sys,shutil,tarfile
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
OUT=Path(r'G:\第一篇论文\30_附条件批准补数与复审_20261117_v1')
staging=OUT/'server_transfer';(staging/'inputs').mkdir(parents=True);(staging/'code').mkdir()
for name in ['candidate_manifest_3500.csv','atomic10_candidate_manifest_3500_FOR_REVIEW.csv','sample_statistics.csv',
 'new10_source_rows.csv','approved_fixed_atomic10_proposal.json','train_source_shards.csv']:
 shutil.copy2(OUT/'inputs'/name,staging/'inputs'/name)
for src,name in [(HERE/'atomic10_data_remote.py','atomic10_data_remote.py'),
 (HERE.parent/'server_data_17128/data_job.py','data_job.py'),(HERE/'training_494ebd3/record_io.py','record_io.py')]:
 shutil.copy2(src,staging/'code'/name)
checks={p.relative_to(staging).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in staging.rglob('*') if p.is_file()}
(staging/'inputs/source_checksums.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
archive=OUT/'atomic10_inputs_code.tar'
with tarfile.open(archive,'w') as t:
 for p in staging.rglob('*'):
  if p.is_file():t.add(p,arcname=p.relative_to(staging).as_posix())
remote='/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_atomic10_review_20261117_v1'
parent='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117'
upload(archive,parent+'/atomic10_inputs_code.tar')
code='''from pathlib import Path
import tarfile,hashlib
p=Path(REMOTE);p.mkdir(exist_ok=False)
archive=Path(ARCHIVE);assert hashlib.sha256(archive.read_bytes()).hexdigest()==DIGEST
with tarfile.open(archive) as t:t.extractall(p,filter='data')
print(str(p/'code/atomic10_data_remote.py'))
'''.replace('REMOTE',repr(remote)).replace('ARCHIVE',repr(parent+'/atomic10_inputs_code.tar')).replace('DIGEST',repr(hashlib.sha256(archive.read_bytes()).hexdigest()))
print(run('/root/miniconda3/bin/python -',code.encode()).stdout.decode())
