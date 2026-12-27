import boto3,csv,hashlib,io,json,zipfile,math,time
from pathlib import Path
from botocore.exceptions import ClientError
s3=boto3.client('s3',region_name='us-west-2')
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/'
def hash_bytes(data):
 return hashlib.sha256(data).hexdigest()
def fetch_result(rel):
 return s3.get_object(Bucket=bucket,Key=prefix+rel)['Body'].read()
def compare(cohort,machine,data):
 with zipfile.ZipFile(io.BytesIO(data)) as zipped:
  for key in ('plan.json','weights.json'):
   assert zipped.read(key)==(Path(cohort)/key).read_bytes(),key
  original={(r['slice'],r['method']):r for r in csv.DictReader((Path(cohort)/'results.csv').open())}
  replay={(r['slice'],r['method']):r for r in csv.DictReader(io.StringIO(zipped.read('results.csv').decode()))}
  assert original.keys()==replay.keys()
  delta={}
  for key,row in original.items():
   new=replay[key]
   for col in ('sites','blocks','metric'):assert row[col]==new[col]
   a,b=float(row['mean_pct']),float(new['mean_pct'])
   if math.isfinite(a) and math.isfinite(b):delta['/'.join(key)]=abs(a-b)
   else:assert math.isnan(a) and math.isnan(b)
  audit=dict(cohort=cohort,machine=machine,replay_sha256=hash_bytes(data),plan_sha256=hash_bytes(zipped.read('plan.json')),weights_sha256=hash_bytes(zipped.read('weights.json')),maximum_abs_score_delta_pp=max(delta.values()),exact_by_seed_csv=zipped.read('by_seed.csv')==(Path(cohort)/'by_seed.csv').read_bytes())
  body=json.dumps(audit,indent=2).encode()
  s3.put_object(Bucket=bucket,Key=prefix+f'parallel_replay/{machine}/{cohort}/replay_verification.json',Body=body)
  print(body.decode(),flush=True)
pending={'single_v1':'virginia','zero_v1':'seoul'}
for i in range(100):
 for cohort,machine in list(pending.items()):
  try:data=fetch_result(f'parallel_replay/{machine}/{cohort}/results.zip')
  except ClientError as err:
   if err.response['Error']['Code'] in ('404','NoSuchKey'):continue
   raise
  compare(cohort,machine,data)
  del pending[cohort]
 if not pending:break
 time.sleep(25)
else:raise RuntimeError(f'Replay missing: {pending}')
