import boto3,tarfile,json,io
from pathlib import Path
home=Path.home()
root=home/'eu18'
model=home/'flair-direct-seed13'
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/'
s3=boto3.client('s3',region_name='us-west-2')
plan=json.loads((root/'zero_v1/plan.json').read_text())
keys={ref[0] for site in plan.values() for ref in site['inputs'].values()}
with tarfile.open('/tmp/eu-seoul-replay.tgz','w:gz') as tar:
 files=list(model.glob('*.py'))+[model/'formal_manifest.json',model/'matched_weight_hashes.json']
 for p in model.glob('forty-zero*'):
  if p.is_dir():files.extend(q for q in p.iterdir() if q.name in ('norm_stats.json','forty_zero_forest_unet.py') or q.suffix=='.pt')
 files.extend((model/'six').glob('DualSup*.pt'))
 files.extend(root/n for n in ['eu_eval.py','eu_summary.py','eu_seoul_run.py','state.json','zero_v1/plan.json','zero_v1/weights.json'])
 for p in files:tar.add(p,arcname=str(p.relative_to(home)))
 for key in sorted(keys):
  blob=s3.get_object(Bucket=bucket,Key=prefix+key)['Body'].read()
  i=tarfile.TarInfo('eu18/replay-inputs/'+key);i.size=len(blob)
  tar.addfile(i,io.BytesIO(blob))
s3.upload_file('/tmp/eu-seoul-replay.tgz',bucket,prefix+'parallel_replay/seoul/inputs.tgz')
print('STAGED',len(keys),flush=True)
