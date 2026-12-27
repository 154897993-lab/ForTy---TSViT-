import csv,collections,json,sys,zipfile,hashlib,subprocess
import numpy as np
import night_plan as p
from pathlib import Path
N=p.N
root=N/'out'
smoke='--check' in sys.argv
files=sorted(root.glob('*.csv'))
if not smoke:assert {f.stem for f in files}==set(p.test)|set(p.extra)
names=['A','DualSup','CACstar']
data=collections.defaultdict(dict)
folder=N/('smoke' if smoke else 'report');folder.mkdir(exist_ok=True)
def writer(name,cols):
 f=(folder/name).open('w',newline='')
 handles.append(f);w=csv.writer(f);w.writerow(cols.split());return w
handles=[]
inventory=writer('coverage.csv','split domain roi status observations fresh clear paired_cloud four_clear four_pairs')
for f in files:
 roi=f.stem;a=json.loads((p.plans/(roi+'.json')).read_text());g=a['group'];d=a['domain']
 obs=a['obs']
 inventory.writerow([g,d,roi,a['status'],len(obs),sum(not x[-1] for x in obs),sum(x[3]==0 for x in obs),sum(x[3]>0 and x[5]!=None for x in obs),int(None not in a['base'] and len(a['base'])==4),int(len(a['multi'])==4 and all(a['multi']))])
 for exp,key,sub,m,*vals in csv.reader(f.open()):
  v=data[g,exp,key,sub].setdefault(roi,np.zeros((3,3,4),np.int64))
  v[names.index(m[:-2]),int(m[-2:])-13]=np.array(vals,int)
def score(x):
 t,f,n,total=np.moveaxis(x,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):
  return np.stack([200*t/(2*t+f+n),100*t/(t+f+n),100*t/(t+f),100*t/(t+n)],-1)
w=writer('metrics.csv','split experiment variant subset regions pixel_evaluations model seed forest_F1 IoU precision recall')
reg=writer('regions.csv','split domain experiment variant subset regions pixel_evaluations model F1 IoU precision recall')
delta=writer('paired_bootstrap.csv','split experiment variant subset regions model delta_vs_A_pp low95 high95 valid_draws clear_noninferiority')
def ci(x):
 rng=np.random.default_rng(13);n=len(x)
 for _ in range(10):
  b=rng.multinomial(n,np.full(n,1/n),size=500)
  yield score((b@x.reshape(n,-1)).reshape(-1,3,3,4))[...,0].mean(2)
for (g,exp,key,sub),rows in sorted(data.items()):
 x=np.stack([rows[r] for r in sorted(rows)])
 assert (x[...,3]==x[:,0,0,3,None,None]).all()
 assert ((x[...,0]+x[...,2])==(x[:,0,0,0]+x[:,0,0,2])[:,None,None]).all()
 s=x.sum(0);scores=score(s);avg=scores.mean(1)
 for j,name in enumerate(names):
  for k,values in enumerate([*scores[j],avg[j]]):w.writerow([g,exp,key,sub,len(x),s[0,0,3],name,[13,14,15,'mean'][k],*values])
 if exp in ('overall','pair','cover','multi'):
  by=collections.defaultdict(list)
  for r,v in rows.items():by[r.split('_')[0]].append(v)
  for d,lst in by.items():
   sums=np.sum(lst,0)
   for j,values in enumerate(score(sums).mean(1)):reg.writerow([g,d,exp,key,sub,len(lst),sums[0,0,3],names[j],*values])
 if exp not in ('overall','cover','pair','multi','newdate','season_count','pairbin'):continue
 boot=np.concatenate(list(ci(x.astype(float))))
 for j in (1,2):
  b=boot[:,j]-boot[:,0];b=b[np.isfinite(b)]
  lo,hi=np.percentile(b,[2.5,97.5]) if len(b) else (np.nan,np.nan)
  verdict='NA'
  if (exp,key,sub)==('overall','sunny','clear'):
   verdict='insufficient' if len(x)<20 or len(b)<4750 else ('supported' if lo>-.5 else 'not_established')
  delta.writerow([g,exp,key,sub,len(x),names[j],avg[j,0]-avg[0,0],lo,hi,len(b),verdict])
for f in handles:f.close()
print('STATS_OK',len(files),len(data),flush=True)
if smoke:sys.exit()
assert all(any(k[1]==exp for k in data) for exp in ['overall','pair','multi','season','cover'])
assert {k[2] for k in data if k[1]=='season'}==set(map(str,range(1,16)))
assert {k[2] for k in data if k[1]=='multi_combo'}==set(map(str,range(16)))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
dest=N/'FLAIR_frozen_night.zip'
with zipfile.ZipFile(dest,'w',8) as z:
 for f in [*folder.glob('*.csv'),*root.glob('*.csv'),*p.plans.glob('*.json'),*Path('.').glob('night_*.py'),*map(Path,['night_run.sh','night_notes.md','night_split.json','six_eval.py','six_meta.gz','night_meta.gz','six_index.csv','flair_zeroAudit.py','flair_prepare_main.py','formal_manifest.json','matched_weight_hashes.json','forty-zero/norm_stats.json','forty-zero/forty_zero_forest_unet.py'])]:
  z.write(f)
with zipfile.ZipFile(dest) as z:assert z.testzip()==None
url='s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/night-frozen-v1/'
def publish(f):
 uri=url+f.name
 subprocess.run(['aws','s3','cp',f,uri,'--only-show-errors'],check=True)
 assert hashlib.sha256(subprocess.check_output(['aws','s3','cp',uri,'-','--only-show-errors'])).hexdigest()==digest(f)
 return digest(f)+'  '+uri
receipt=N/'receipt.txt';receipt.write_text(publish(dest)+'\n')
print('NIGHT_S3_VERIFIED',publish(receipt),flush=True)
