import boto3,csv,hashlib,io,json,zipfile
from botocore.config import Config
from pathlib import Path
bucket='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/parallel_replay/'
s3=boto3.client('s3',region_name='us-west-2',config=Config(signature_version='s3v4'))
def get(rel):
 r=s3.get_object(Bucket=bucket,Key=prefix+rel)
 b=r['Body'].read()
 return b,dict(key=prefix+rel,sha256=hashlib.sha256(b).hexdigest(),etag=r['ETag'],bytes=len(b),get_request_id=r['ResponseMetadata']['RequestId'],last_modified=r['LastModified'].isoformat())
reports=[]
out=io.BytesIO()
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as package:
 for kind,path,sites,put_id in [
  ('single_season','virginia/single_v1/',1862,'PNM5Z6VR4MD6K4N0'),
  ('four_season','seoul/zero_v1/',13,'TB3FB5HC7X1GQG1V')]:
  data,receipt=get(path+'results.zip')
  verify,audit_receipt=get(path+'replay_verification.json')
  audit=json.loads(verify)
  assert receipt['sha256']==audit['replay_sha256']
  receipt['put_request_id']=put_id
  with zipfile.ZipFile(io.BytesIO(data)) as z:
   assert z.testzip() is None
   scores=z.read('results.csv')
   results={(r['slice'],r['method']):r for r in csv.DictReader(io.StringIO(scores.decode())) if r['slice'] in ('clear','cloudy','covered')}
   assert len(results)==9
   assert all(int(r['sites'])==sites for r in results.values())
   for m in ['A','DualSup','CACstar']:
    print(kind,m,[(round(float(results[k,m]['mean_pct']),4),round(float(results[k,m]['vs_A_pp']),4)) for k in ('clear','cloudy','covered')],flush=True)
   package.writestr(kind+'/results.csv',scores)
   package.writestr(kind+'/by_seed.csv',z.read('by_seed.csv'))
   package.writestr(kind+'/same_pixels_retention.csv',z.read('retention.csv'))
  package.writestr(kind+'/full_results.zip',data)
  package.writestr(kind+'/replay_verification.json',verify)
  reports.append(dict(cohort=kind,sites=sites,result=receipt,verification_object=audit_receipt))
 package.writestr('S3_receipts.json',json.dumps(reports,indent=2))
 package.writestr('README.txt',"""SSL4EO-EU-Forest zero-training external transfer. Frozen ForTy A, DualSup, and CAC* checkpoints, three seeds each. Main metrics are forest F1 (%) and changes versus A in percentage points. single_season: 1862 sites, one seasonal observation per input. four_season: 13 sites, four clear seasonal inputs as reference and one season changed to actual cloud imagery. Report each cohort separately. The small four-season subset is supplementary. Single-season cloudy mean differences vary by seed. S3_receipts.json records the source result uploads and this package's source read-backs. Each full_results.zip includes the evaluation plan and detailed counts.
""")
data=out.getvalue()
with zipfile.ZipFile(io.BytesIO(data)) as z:assert z.testzip() is None
key='ForTy_SSL4EO-EU-Forest_transfer_results.zip'
digest=hashlib.sha256(data).hexdigest()
r=s3.put_object(Bucket=bucket,Key=prefix+key,Body=data,Metadata={'sha256':digest})
actual,meta=get(key)
assert actual==data and meta['sha256']==digest
print(json.dumps(dict(meta,put_request_id=r['ResponseMetadata']['RequestId'])),flush=True)
