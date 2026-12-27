import sys,json,os,hashlib
from pathlib import Path
import eu_eval as experiment

cohort,site=sys.argv[1:]
source=experiment.root/cohort/'plan.json'
experiment.out=experiment.root/'parallel_replay'/site/cohort
experiment.out.mkdir(parents=True,exist_ok=True)
def upload(name,data):
 key=experiment.P+'parallel_replay/'+site+'/'+cohort+'/'+name
 digest=hashlib.sha256(data).hexdigest()
 result=experiment.s3.put_object(Bucket=experiment.B,Key=key,Body=data,Metadata={'sha256':digest})
 if name.endswith('.zip'):
  stored=experiment.s3.get_object(Bucket=experiment.B,Key=key)['Body'].read()
  if hashlib.sha256(stored).hexdigest()!=digest:raise RuntimeError('ZIP checksum mismatch')
 return [key,len(data),digest,result['ETag'],result['ResponseMetadata']['RequestId']]
experiment.put=upload
experiment.plan=lambda:json.loads(source.read_text())
for name in ('plan.json','weights.json'):
 (experiment.out/name).write_bytes((source.parent/name).read_bytes())
experiment.run()
