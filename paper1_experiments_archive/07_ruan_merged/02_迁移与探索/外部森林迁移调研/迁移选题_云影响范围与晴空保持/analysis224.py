"""Paired analysis. Read signed margins and probabilities from S3, write only to experiment prefix."""
import numpy as np, boto3, json, io, csv, fcntl, time, hashlib, traceback, zipfile, concurrent.futures as cf
from pathlib import Path
out=Path('idea224_v3')
lock=open(out/'analysis.lock','w')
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
def fetch(k):
 name,size,h,*_=json.load(open(out/(k+'.receipt')))
 assert name==P+'scores/'+k+'.npz'
 b=s3.get_object(Bucket=B,Key=name)['Body'].read()
 assert len(b)==size and sha(b)==h
 with np.load(io.BytesIO(b),allow_pickle=False) as a:return dict(a)
def cm(p,t):
 a=int(np.count_nonzero(p&t))
 return [a,int(p.sum())-a,int(t.sum())-a,t.size]
def ranks(x,t):
 ii=np.argsort(-x,kind='stable')
 v=x[ii];s=t[ii].cumsum()
 end=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1]
 ap=float(np.dot(np.diff(np.r_[0,s[end]]),s[end]/(end+1))/s[-1]) if s[-1] else None
 return np.r_[0,s],ap
def dilation(c,r):
 v=np.pad(c,r);a=np.zeros_like(c)
 for x in range(-r,r+1):
  h=int((r*r-x*x)**.5)
  a |= np.lib.stride_tricks.sliding_window_view(v[r+x:r+x+264,r-h:r+264+h],2*h+1,axis=1).any(-1)
 return a
names=['A','CAC','Dual']
def analyze(k,d):
 y=d['y']>0
 n=int(d['n'])
 assert n==len(plan[k]['rows'])
 data={'site':k,'group':plan[k]['group'],'n':n,'pairs':[],
       'diff':{i[5:]:v.tolist() for i,v in d.items() if i.startswith('diff_')}}
 clear=d['clear']>=0
 data['clear']=[cm(p,y) for p in clear]
 assert np.array_equal(data['clear'],d['cm_clear'])
 for j in range(n):
  read=lambda label:d[label+str(j)]
  s=read('scl');c=np.isin(s,[8,9,10]);shadow=s==3
  b2,b6,b12=[dilation(c,h) for h in [2,6,12]]
  masks={'in':c,'shadow':shadow,'d0_20':b2&~c&~shadow,'d20_60':b6&~b2&~shadow,'d60_120':b12&~b6&~shadow,'d120plus':~b12&~shadow}
  assert (np.stack(list(masks.values())).sum(0)==1).all()
  masks.update({'scl'+str(int(i)):s==i for i in np.unique(s)})
  m=read('raw');p=read('prob');r=read('ref');alt=read('alt')
  assert np.isfinite(alt).all() and np.isfinite(p).all()
  rec={'days':read('days').tolist(),'season':int(read('season')),'seeds':[]}
  t=y[c];N=t.size;T=int(t.sum())
  for a in range(3):
   z=3*a;mm=m[z:z+3];pp=p[z:z+3];R=r[z:z+3]>=0
   A,C,D=mm>=0
   u,w,l,f=alt[:,a]>=0
   summary={};area={};ap={};joint={};fix={}
   full=dict(A=A,CAC=C,Dual=D,A_mask=u,A_shift=w,A_median=l,Vote3=(A&C)|(A&D)|(C&D))
   for h,H in [('CAC',C),('Dual',D)]:
    idx=1 if h=='CAC' else 2
    mean=(pp[0]+pp[idx])>=1
    full.update({h+'_'+key:v for key,v in dict(
      hard=np.where(c,H,A),hard_shadow=np.where(c|shadow,H,A),
      dil20=np.where(b2,H,A),dil60=np.where(b6,H,A),dil120=np.where(b12,H,A),
      one=A|(c&H&u),both=np.where(c&(H==u),H,A),both60=np.where(b6&(H==u),H,A),
      shift=A|(c&H&w),median=A|(c&H&l),meanprob=mean,
      conf=np.where(abs(pp[idx]-.5)>abs(pp[0]-.5),H,A),
      oracle=np.where(A==y,A,H)).items()})
    for region,mask in masks.items():
     if not mask.any():continue
     up=(~A)&H&mask;down=A&(~H)&mask
     joint[h+'_'+region]=[int(v.sum()) for v in (mask,up&y,up&~y,down&~y,down&y,(A!=y)&(H!=y))]
    eligible=(~A)&H&c
    K=int((eligible&u).sum());tt=y[eligible]
    rng=np.random.default_rng(int(k)*1000+j*10+a)
    for criterion,score in [('delta',alt[0,a][eligible]-mm[0][eligible]),('base',mm[0][eligible]),('expert',mm[idx][eligible]),('random',rng.random(tt.size))]:
     sel=np.argsort(-score,kind='stable')[:K]
     fix[h+'_'+criterion]=[int(tt[sel].sum()),K,int(tt.sum()),tt.size]
    fix[h+'_one']=[int((eligible&u&y).sum()),K,int(tt.sum()),tt.size]
   for label,pred in full.items():
    summary['cloudy/'+label]=cm(pred,y)
    summary['covered/'+label]=cm(pred[c],t)
   for label,pred in zip(names,R):summary['reference/'+label]=cm(pred[c],t)
   summary['reference/A_mask']=cm(f[c],t)
   for region,mask in masks.items():
    if mask.any():
     for label in ('A','CAC','Dual','CAC_both60','Dual_both60'):
      summary[region+'/'+label]=cm(full[label][mask],y[mask])
   # Compare rankings at the same forest quantity inside the very same cloud mask.
   Ks={name:int((v[c]>=0).sum()) for name,v in zip(names,mm)}
   Ks.update({'p'+str(i):round(N*i/100) for i in range(10,100,10)})
   for method,v in zip(names,mm):
    prefix,ap[method]=ranks(v[c],t)
    for budget,K in Ks.items():
     tp=int(prefix[K])
     area[budget+'/'+method]=[tp,K-tp,T-tp,N]
    assert area[method+'/'+method]==summary['covered/'+method]
   rec['seeds'].append(dict(cm=summary,area=area,ap=ap,joint=joint,fix=fix))
  data['pairs'].append(rec)
 for key in ['cloudy','covered','reference']:
  a=np.array([[s['cm'][key+'/'+h] for s in pair['seeds'] for h in names] for pair in data['pairs']]).sum(0)
  assert np.array_equal(a,d['cm_'+key]),(k,key)
 return data
def work(k):
 r=analyze(k,fetch(k))
 b=json.dumps(r,separators=(',',':')).encode()
 receipt=put('counts/'+k+'.json',b)
 save(out/(k+'.counts'),b)
 save(out/(k+'.verified'),json.dumps(receipt).encode())
 print('ANALYZED',k,r['n'],flush=True)
def main():
 put('analysis224.py',Path(__file__).read_bytes())
 tries=0
 with cf.ThreadPoolExecutor(2) as workers:
  while True:
   pending=[k for k in plan if not (out/(k+'.verified')).exists()]
   if not pending:break
   ready=[k for k in pending if (out/(k+'.receipt')).exists()]
   if not ready:
    if (out/'gpu_done.json').exists():raise RuntimeError('incomplete receipts')
    time.sleep(8);continue
   for f in cf.as_completed([workers.submit(work,k) for k in ready]):
    try:f.result()
    except Exception:
     tries+=1;traceback.print_exc()
     if tries>=3:raise
 r=put('analysis_receipts.json',json.dumps({k:json.load(open(out/(k+'.verified'))) for k in plan}).encode())
 save(out/'analysis_done.json',json.dumps(r).encode())
 print('ANALYSIS_DONE',r,flush=True)
if __name__=='__main__':main()
