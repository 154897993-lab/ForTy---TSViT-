import os,sys,hashlib,json,csv,zipfile,boto3,io,numpy as np,subprocess
from pathlib import Path
import recover as r
assert __debug__ and not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
base=Path.cwd();home=Path.home()/'flair-direct-seed13';temp=Path('/opt/dlami/nvme/p1_qual_v05')
out=base/'work';os.chdir(temp)
client=boto3.client('s3',region_name='us-west-2')
result=client.get_object(Bucket='paper1-forty-20261125-7a4c',Key='external-forest/flair-hub-main-v1/night-frozen-v1/FLAIR_frozen_night.zip')
raw=result['Body'].read();sha=r.H(raw)
assert sha=='bfd40f5f4d4e26b4cb7f4dc693a0f94fd04342312f6e999b03b7911d414f84d7'
z=zipfile.ZipFile(io.BytesIO(raw))
(out/'fr_read.json').write_text(json.dumps(dict(file='FLAIR_frozen_night.zip',sha256=sha,request=result['ResponseMetadata']['RequestId'])))
for n in ['night_eval.py','night_plan.py','six_eval.py','flair_zeroAudit.py','formal_manifest.json','matched_weight_hashes.json','forty-zero/forty_zero_forest_unet.py','forty-zero/norm_stats.json']:
 assert z.read(n)==(home/n).read_bytes(),n
for n in ['six_meta.gz','night_split.json']:Path(n).write_bytes(z.read(n))
for n in ['forty-zero','forty-zero14','forty-zero15','formal_manifest.json','matched_weight_hashes.json',*['six/DualSup'+str(k)+'.pt' for k in [13,14,15]]]:
 if not Path(n).exists():Path(n).symlink_to(home/n)
sys.path.insert(0,str(home))
import night_eval as ne
import six_eval as e
import torch
print(torch.__version__,torch.cuda.get_device_name(),flush=True)
def record(batch):
 m=orig(batch);values.extend(m.transpose(1,0,2,3));return m
orig=e.predict;e.predict=record
diff=[];inputs=[];paired=[]
for a in r.read('fr_cases.json'):
 roi=a['roi'];key='night/plans/'+roi+'.json';Path(key).write_bytes(z.read(key))
 table=json.loads(z.read(key));assert table['obs']==a['obs'] and table['base']==a['base']
 ne.outdir=Path('night/recheck_'+str(os.getpid()));ne.outdir.mkdir(exist_ok=True)
 values=[];ne.run(roi)
 ids=sorted(set(row[0] for row in a['obs'])|{row[5] for row in a['obs']if row[5] is not None})
 pred=dict(zip(ids,values))
 def counts(s):return {tuple(t[:4]):np.array(t[4:],dtype=np.int64)for t in csv.reader(s.splitlines()) if t[0]in ('overall','pair') and t[3].endswith('13')}
 old=counts(z.read('night/out/'+roi+'.csv').decode())
 new=counts((ne.outdir/(roi+'.csv')).read_text())
 assert old.keys()==new.keys()
 for t,b in old.items():
  m=new[t];assert m[3]==b[3] and m[0]+m[2]==b[0]+b[2]
  def score(q):return 200*q[0]/max(1,2*q[0]+q[1]+q[2])
  diff.append([roi,*t,*b,*m,score(m)-score(b)])
 print(roi,len(ids),len(old),'max count deviation',max(abs(new[t]-old[t]).max()for t in old),flush=True)
 with np.load('six/'+roi+'.npz') as q:y,x,c,s,d=[q[k] for k in ['y','x','c','s','dates']]
 i,j,k=a['index'],a['ref_index'],a['season'];h,w=y.shape
 assert d[i]==a['cloud'] and d[j]==a['ref'] and d[a['base']].tolist()==a['base_dates']
 valid=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
 flag=valid[i]&(c[i]>=60);assert abs(flag.sum()/valid[i].sum()-a['fraction'])<1e-8
 common=valid[i]&valid[j]&(c[j]==0);assert (common&flag).any()
 def lab(q):return np.where(common,q,2).astype('uint8')
 inputs.append((roi,[r.rgb(x[j]),r.rgb(x[i]),lab(flag),lab(y==1)]))
 for pos in [j,i]:
  maps=[lab(pred[pos][list(e.M).index(name),:h,:w])for name in r.names]
  paired.append((roi,[r.rgb(x[pos]),lab(y==1),*maps]))
with (out/'FR_audit.csv').open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow('roi scope scene area model old_TP old_FP old_FN old_N new_TP new_FP new_FN new_N delta_F1pp'.split());writer.writerows(diff)
for n,rows in [('FR_inputs',inputs),('FR_matched',paired)]:
 np.savez_compressed(out/(n+'.npz'),**{f'p{i}_{j}':v for i,row in enumerate(rows) for j,v in enumerate(row[1])})
print('DONE',len(diff),sum(row[5:9]!=row[9:13]for row in diff),max(abs(row[-1])for row in diff))

