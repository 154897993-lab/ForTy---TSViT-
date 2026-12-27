import io,json,os
from urllib.request import Request,urlopen
import eu_eval as experiment
from pathlib import Path
root=experiment.root
experiment.out=root/'parallel_replay'/'seoul'/'zero_v1'
experiment.out.mkdir(parents=True,exist_ok=True)
for name in ('plan.json','weights.json'):
 (experiment.out/name).write_bytes((root/'zero_v1'/name).read_bytes())
class InputArchive:
 def get_object(self,Bucket,Key):
  data=(root/'replay-inputs'/Key.removeprefix(experiment.P)).read_bytes()
  return {'Body':io.BytesIO(data)}
experiment.s3=InputArchive()
experiment.plan=lambda:json.loads((experiment.out/'plan.json').read_bytes())
def upload(name,data):
 if name=='results.zip':
  url=(root/'seoul-upload.url').read_text().strip()
  with urlopen(Request(url,data=data,method='PUT'),timeout=120) as response:
   print('ARCHIVED',response.status,experiment.sha(data),response.headers.get('x-amz-request-id'),flush=True)
 return [name,len(data),experiment.sha(data)]
experiment.put=upload
experiment.run()
