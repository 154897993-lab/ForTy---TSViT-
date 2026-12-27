import boto3,io,zipfile,json,csv,hashlib,numpy as np
s=boto3.client('s3',region_name='us-west-2')
b='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/'
sha=lambda x:hashlib.sha256(x).hexdigest()
def get(k):
 r=s.get_object(Bucket=b,Key=k);buf=r['Body'].read();assert sha(buf)==r['Metadata']['sha256']
 return buf


from pathlib import Path
import time
while not any(x.startswith('VERIFIED [') for x in Path('diag10.log').read_text().splitlines()):
 if 'Traceback' in Path('diag10.log').read_text().split('FROZEN')[-1]:raise RuntimeError('diag10 failed')
 time.sleep(5)
def openpack(name):
 meta=get(prefix+name)
 k,n,h,et,rid=json.loads(meta)
 blob=get(k);assert sha(blob)==h and len(blob)==n
 z=zipfile.ZipFile(io.BytesIO(blob));assert z.testzip() is None
 return z,meta
x,rx=openpack('idea224_diag09/summer_report_receipt.json')
y,ry=openpack('idea224_diag10/receipt.json')
dat=json.loads(y.read('counts.json'));m=json.loads(y.read('dev_ready.json'))
assert len(dat)==190 and set(dat)==set(m['receipts'])==set(m['rows'])
assert all(sha(json.dumps(dat[k],sort_keys=True).encode())==r[2] for k,r in m['receipts'].items())
assert y.read('weights.json')==get(prefix+'idea224_mask/weights.json')
selected=[o['count'] for r in dat.values() for o in r['events'] if 6<=int(o['day'][5:7])<=8]
assert len(selected)==404
t,p,g,v=np.moveaxis(np.sum(selected,axis=0),-1,0)
F=(200*t/(2*t+p+g)).mean(-1)
lines=list(csv.DictReader(io.StringIO(y.read('comparison.csv').decode())))
assert len(lines)==8
for item in lines:
 i=0 if item['model']=='D' else 5
 j=2+3*['zero','local','time','half'].index(item['mode'])
 assert np.allclose(F[[0,j,j+1,j+2],i],[float(item[h]) for h in ['clear','B07','B08','both']],atol=1e-8,rtol=0)
 print(item['model'],item['mode'],np.round([float(s) for s in list(item.values())[2:]],3).tolist())
q=io.BytesIO()
with zipfile.ZipFile(q,'w',zipfile.ZIP_DEFLATED) as z:
 for k in x.namelist():z.writestr(k,x.read(k))
 z.writestr('original_receipt.json',rx)
 z.writestr('joint_190.csv',y.read('comparison.csv'))
 z.writestr('idea224_diag10/receipt.json',ry)
 for k in y.namelist():z.writestr('idea224_diag10/'+k,y.read(k))
 z.write(Path(__file__),'check_summer.py')
 z.writestr('joint_notes.txt',('joint_190.csv 比较单独扰动 B07、单独扰动 B08、同步扰动二者。zero、local、time、half 分别代表训练均值、地块内夏季均值、春秋反射率均值、向训练均值收缩一半。依据单波段分析后追加，仍为同一开发集。以地理块配对重采样，正差值表示二者同步扰动优于仅扰动 B07，并不表示优于原始完整输入。').encode('utf-8-sig'))
assert zipfile.ZipFile(q).testzip() is None
def put(k,blob):
 key=prefix+'idea224_diag10/'+k
 r=s.put_object(Bucket=b,Key=key,Body=blob,Metadata={'sha256':sha(blob)})
 assert get(key)==blob
 return [key,len(blob),sha(blob),r['ETag'],r['ResponseMetadata']['RequestId']]
r=put('summer_evidence.zip',q.getvalue())
put('summer_evidence_receipt.json',json.dumps(r).encode())
print('VERIFIED',r)
