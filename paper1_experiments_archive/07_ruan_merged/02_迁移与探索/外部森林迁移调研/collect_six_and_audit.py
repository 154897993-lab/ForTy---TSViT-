import csv,hashlib,json,zipfile,collections
from pathlib import Path
import numpy as np
base=Path('delivery');base.mkdir(exist_ok=True)
with zipfile.ZipFile(base/'resample_6.zip','w') as bundle:
 for i in range(27,33):
  folder=Path(f'opt/{i:04d}')
  z=folder/f'flair-opt-v1-{i:04d}.zip'
  receipt=folder/'receipt.txt'
  sha,uri=receipt.read_text().split()
  assert uri.endswith('/'+z.name) and hashlib.sha256(z.read_bytes()).hexdigest()==sha
  assert hashlib.sha256(receipt.read_bytes()).hexdigest() in (folder/'log').read_text()
  with zipfile.ZipFile(z) as saved:assert saved.testzip() is None
  for f,n in [(z,z.name),(receipt,'S3_receipt.txt'),(folder/'report/metrics.csv','metrics.csv')]:
   bundle.write(f,f'{folder.name}/{n}')
  print('VERIFIED',i)
print('DELIVERY_SHA',hashlib.sha256((base/'resample_6.zip').read_bytes()).hexdigest())
plans=[json.loads(f.read_text()) for f in Path('night/plans').glob('*.json')]
stats=collections.defaultdict(list)
scores=collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
audit=[]
for r in plans:
 g=r['group']
 if g not in ('test_seen','test_other'):continue
 roi=r['roi']
 with np.load(Path('six')/(roi+'.npz')) as f:y=f['y'];dates=f['dates']
 raw=[int((y==1).sum()),int((y==0).sum()),len(r['obs']),sum(v[3]==0 for v in r['obs']),sum(x is not None for x in r['base']),len(dates)]
 stats[g].append(raw)
 for row in csv.reader((Path('night/out')/(roi+'.csv')).open()):
  exp,key,sub,model,*v=row
  if (exp,key,sub) in [('overall','sunny','clear'),('overall','cloudy','all'),('pair','real','cloud')]:
   vec=np.array(v,int);scores[g,exp,key,sub,model]+=vec
   audit.append([g,r['domain'],roi,*raw,exp,key,sub,model,*v])
with (base/'roi_audit.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('group domain roi label_forest label_other observations clear_dates base_seasons all_dates experiment variant subset model tp fp fn pixels'.split());w.writerows(audit)
for g,values in stats.items():
 a=np.array(values);print('STATS',g,len(a),'no forest',sum(a[:,0]==0),'lt25',sum(a[:,0]<25),'total',a.sum(0),'median',np.median(a,axis=0),'four',sum(a[:,4]==4))
for k,(t,f,n,v) in sorted(scores.items()):
 if k[-1].endswith('13'):
  print('CM',*k,t,f,n,v,'prevalence',round(100*(t+n)/v,3),'predicted',round(100*(t+f)/v,3))
