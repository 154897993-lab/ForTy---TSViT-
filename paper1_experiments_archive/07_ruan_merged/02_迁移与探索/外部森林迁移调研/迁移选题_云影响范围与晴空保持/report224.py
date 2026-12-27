"""Paired analysis. Read signed margins and probabilities from S3, write only to experiment prefix."""
import numpy as np, boto3, json, io, csv, fcntl, time, hashlib, traceback, zipfile, concurrent.futures as cf
from pathlib import Path
out=Path('idea224_v3')
lock=open(out/'report.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
plan=json.loads((out/'plan.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((out/'plan.json').read_bytes())=='fbb18f789ee585941a033f7ba33dff249590720db9a9ae956ab0ad7a2302aaf8'
B='paper1-forty-20261125-7a4c'
P='external-forest/ssl4eo-eu-forest-2018-v1/'+out.name+'/'
s3=boto3.client('s3',region_name='us-west-2')
def put(k,b):
 r=s3.put_object(Bucket=B,Key=P+k,Body=b,Metadata={'sha256':sha(b)})
 assert sha(s3.get_object(Bucket=B,Key=P+k)['Body'].read())==sha(b)
 return [P+k,len(b),sha(b),r['ETag'],r['ResponseMetadata']['RequestId']]
def save(path,b):
 tmp=path.with_suffix('.tmp')
 tmp.write_bytes(b);tmp.replace(path)
names=['A','CAC','Dual']
while not (out/'analysis_done.json').is_file() or not (out/'gpu_done.json').is_file():
 time.sleep(8)
G=sorted(set(row['group'] for row in plan.values()))
assert len(G)==112
from collections import defaultdict
tables={}
def record(name,fields):
 buf=io.StringIO();writer=csv.writer(buf)
 writer.writerow(fields.split());tables[name]=buf
 return writer.writerow
def dump(k,b):tables[k]=b
D=defaultdict(lambda:np.zeros((len(G),3,4),dtype=np.int64))
joint=defaultdict(lambda:np.zeros(6,dtype=np.int64))
fix=defaultdict(lambda:np.zeros(4,dtype=np.int64))
aps=defaultdict(list)
delta=defaultdict(lambda:np.zeros((9,4),dtype=np.int64))
pairs=0
emit=record('paired_counts.csv','site group clear_date cloud_date seed part method TP FP FN N')
emit_decomp=record('quantity_location.csv','site clear_date cloud_date seed method TP FP FN N Q_count L_count')
emitap=record('AP.csv','site clear_date cloud_date seed method average_precision')
for k,v in plan.items():
 b=(out/(k+'.counts')).read_bytes()
 receipt=json.loads((out/(k+'.verified')).read_bytes())
 assert sha(b)==receipt[2]
 item=json.loads(b)
 assert item['site']==k and item['group']==v['group']
 i=G.index(item['group'])
 for name,d in item['diff'].items():delta[name]+=d
 for j in range(3):
  for ix,name in enumerate(names):
   D['clear/'+name][i,j]+=item['clear'][3*j+ix]
 for r in item['pairs']:
  pairs+=1
  for j,seed in enumerate(r['seeds']):
   lead=[k,*r['days'],j+13]
   for name,m in seed['cm'].items():
    D[name][i,j]+=m
    sl,method=name.split('/')
    if sl in ['cloudy','covered','reference']:
     emit([k,v['group'],*r['days'],13+j,sl,method,*m])
    if sl=='covered' and method in names:
     emit_decomp(lead+[method,*m,abs(m[1]-m[2]),2*min(m[1],m[2])])
   for name,m in seed['area'].items():D['K_'+name][i,j]+=m
   for name,m in seed['joint'].items():joint[name]+=m
   for name,m in seed['fix'].items():fix[name]+=m
   for name,val in seed['ap'].items():
    emitap(lead+[name,val])
    if val is not None:aps[name].append(val)
assert pairs==814
def f(m):
 t,p,n,v=np.moveaxis(m.astype(float),-1,0)
 with np.errstate(invalid='ignore',divide='ignore'):return 200*t/(2*t+p+n)
def score(m):return np.mean(f(m),axis=-1)
def col(k):return D[k].sum(0)
def val(k):return score(col(k))
for name in names:
 assert col('covered/'+name)[:,3].tolist()==[21523180]*3
 assert np.array_equal(col('K_'+name+'/'+name),col('covered/'+name))
 assert np.array_equal(col('covered/'+name),col('in/'+name))
for name in ['CAC','Dual']:
 assert np.array_equal(col('covered/'+name+'_hard'),col('covered/'+name))
 assert np.array_equal(col('cloudy/'+name+'_hard'),col('cloudy/A')-col('covered/A')+col('covered/'+name))
emit=record('scores.csv','slice method seed13_F1 seed14_F1 seed15_F1 mean_F1 precision recall FPR N_per_seed')
for key in sorted(D):
 m=col(key);t,p,n,v=m.T
 with np.errstate(invalid='ignore',divide='ignore'):
  emit(key.split('/')+[*f(m),score(m),np.mean(100*t/(t+p)),np.mean(100*t/(t+n)),np.mean(100*p/(v-t-n)),v[0]])
emit=record('drift.csv','slice method previous_F1 rerun_F1 delta_pp')
drift=[]
for sl in delta:
 for i,name in enumerate(names):
  m=col(sl+'/'+name);prev=score(m-delta[sl][i::3])
  drift.append(abs(score(m)-prev))
  emit([sl,name,prev,score(m),score(m)-prev])
emit=record('joint.csv','expert_region pixel_seed_obs A_FN_corrected A_TN_damaged A_FP_corrected A_TP_damaged shared_errors')
for name,m in sorted(joint.items()):emit([name,*m])
emit=record('equal_additions.csv','selector hits selected eligible_true eligible_total hits_pct')
for name,m in sorted(fix.items()):emit([name,*m,100*m[0]/m[1] if m[1] else None])
rng=np.random.default_rng(13)
w=rng.multinomial(len(G),[1/len(G)]*len(G),size=5000).astype(float)
@__import__('functools').lru_cache(None)
def boots(k):
 return score((w@D[k].reshape(len(G),-1)).reshape(-1,3,4))
emit=record('comparisons.csv','left right delta_pp paired_spatial_lower paired_spatial_upper')
def comp(l,r):
 diff=boots(l)-boots(r)
 lo,hi=np.nanpercentile(diff,[2.5,97.5])
 emit([l,r,val(l)-val(r),lo,hi])
 return f'{val(l)-val(r):+.3f} [{lo:+.3f}, {hi:+.3f}]'
lines=['SSL4EO-EU-Forest | 224 plots, 112 spatial blocks, 1710 plot-dates, 814 pairs',
       'Frozen 9 weights, seeds 13/14/15. Forest F1 (%), paired 1-degree spatial bootstrap 5000. Exploratory only.',
       'No fitting. Same-device logits vs original argmax matched pixelwise. Max absolute pooled drift from historic F1: %.6f pp'%max(drift)]
for sl in ['clear','cloudy','covered','reference']:
 lines.append(sl+'  '+'  '.join('%s %.4f'%(name,val(sl+'/'+name)) for name in names))
 for name in ['CAC','Dual']:comp(sl+'/'+name,sl+'/A')
for budget in names+['p'+str(i) for i in range(10,100,10)]:
 base='K_'+budget+'/'
 lines.append(base+'  '+' '.join('%s %.3f'%(h,val(base+h)) for h in names)+'  CAC-A '+comp(base+'CAC',base+'A')+' Dual-A '+comp(base+'Dual',base+'A'))
lines.append('Pair-seed mean AP (%) '+str({k:[len(v),round(100*np.mean(v),4)] for k,v in aps.items()}))
for h in ['CAC','Dual']:
 for sl in ['cloudy','covered']:
  for name in ['hard','hard_shadow','dil20','dil60','dil120','one','both','both60','shift','median','meanprob','conf','oracle']:
   key=sl+'/'+h+'_'+name
   lines.append(key+' %.3f vs expert '%val(key)+comp(key,sl+'/'+h)+' vs hard '+comp(key,sl+'/'+h+'_hard'))
  for name in ['A_mask','A_shift','A_median','Vote3']:comp(sl+'/'+name,sl+'/'+h)
 for region in ['shadow','d0_20','d20_60','d60_120','d120plus']:
  comp(region+'/'+h,region+'/A')
for k in ['CAC','Dual']:
 key='K_'+k+'/'
 lines.append(k+' raw minus A = location at expert K + A quantity change: %.3f = %.3f + %.3f'%(val('covered/'+k)-val('covered/A'),val(key+k)-val(key+'A'),val(key+'A')-val('covered/A')))
print('\n'.join(lines[:12]+lines[-2:]),flush=True)
dump('summary.txt',('\n'.join(lines)+'\n').encode())
put('report224.py',Path(__file__).read_bytes())
manifest={}
for name in ['gpu_receipts','analysis_receipts']:
 r=json.loads((out/(name.split('_')[0]+'_done.json')).read_bytes())
 blob=s3.get_object(Bucket=B,Key=r[0])['Body'].read()
 assert sha(blob)==r[2] and set(json.loads(blob))==set(plan)
 dump(name+'.json',blob);manifest[name]=r
dump('manifest.json',json.dumps(manifest,indent=2).encode())
for name in ['weights.json','gpu224_v3.py','eu_eval.py','six_eval.py']:
 dump('code/'+name,(out/name).read_bytes())
for name in ['analysis224.py','report224.py']:dump('code/'+name,Path(name).read_bytes())
dump('protocol.txt',b"""Exploratory data only. Not an independent holdout.
CAC=CAC*, Dual=DualSup. K_A, K_Dual, K_CAC use the indicated model's positive count on each paired cloud footprint per seed. Scores from descending logit margins, ties by flat index.
Mean AP is pair-seed macro excluding no-positive cases. F1 is pooled pixels per seed then three-seed mean. Deltas in pp.
A_mask: A with seasonal mean replacement at detected SCL 8/9/10. A_shift: shifted mask. A_median: tile median. A_mask in reference is the clear placebo.
hard: expert inside cloud. hard_shadow: plus SCL3. dilNN: buffer in metres (10m grid). one: A OR expert and masked A inside. both: majority inside. both60: majority out to 60m. shift/median: one using corresponding perturbation.
meanprob/conf: equal mean or confidence using two-class probability sum. Vote3: A, CAC, Dual. oracle: use label to choose between A and expert; impossible to deploy.
joint.csv and equal_additions.csv pool observations over seeds. Q_count=abs(FP-FN), L_count=2*min(FP,FN); divide by N. Independent cloud masks and new regions not evaluated.
S3 receipt format: key, bytes, SHA256, ETag, request ID. Scores were read back and checked before analysis. No season replacement with the paired clear date in the proposed routing.
""")
payload=io.BytesIO()
with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED) as z:
 for name,obj in tables.items():
  b=obj.getvalue().encode('utf-8-sig') if isinstance(obj,io.StringIO) else obj
  z.writestr(name,b)
assert zipfile.ZipFile(payload).testzip() is None
name='Idea224_audited.zip';blob=payload.getvalue()
rec=put(name,blob)
save(out/name,blob);save(out/'report_receipt.json',json.dumps(rec).encode())
print('FINAL_VERIFIED',rec,flush=True)
