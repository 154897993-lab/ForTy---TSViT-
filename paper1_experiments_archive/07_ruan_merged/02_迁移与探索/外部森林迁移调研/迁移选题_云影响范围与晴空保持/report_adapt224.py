import boto3,json,hashlib,collections,concurrent.futures as cf
from pathlib import Path
s=boto3.client('s3',region_name='us-west-2')
b='paper1-forty-20261125-7a4c'
base='external-forest/ssl4eo-eu-forest-2018-v1/'
sha=lambda x:hashlib.sha256(x).hexdigest()
def get(k):
 r=s.get_object(Bucket=b,Key=k);blob=r['Body'].read();assert sha(blob)==r['Metadata']['sha256']
 return blob

import numpy as np,io,csv,time,zipfile,fcntl,sys
d=Path('idea224_adapt01');p=base+d.name+'/'
lock=open(d/'summary.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (d/'done.json').exists():
 if 'Traceback' in Path('adapt224.log').read_text().split('FROZEN')[-1]:raise RuntimeError('verify adapt224.log')
 time.sleep(4)
def receipt(rr):
 key,n,h,etag,rid=rr
 assert key.startswith(p) and rid
 v=get(key);assert n==len(v) and sha(v)==h
 return v
def put(name,blob):
 r=s.put_object(Bucket=b,Key=p+name,Body=blob,Metadata={'sha256':sha(blob)})
 assert get(p+name)==blob
 return [p+name,len(blob),sha(blob),r['ETag'],r['ResponseMetadata']['RequestId']]
manifest=json.loads(receipt(json.loads((d/'done.json').read_bytes())))
plan=json.loads(get(p+'plan.json'));assert set(plan)==set(manifest) and len(plan)==224
assert sha(get(p+'plan.json'))=='fbb18f789ee585941a033f7ba33dff249590720db9a9ae956ab0ad7a2302aaf8'
assert get(p+'weights.json')==get(base+'idea224_mask/weights.json')
G=sorted({v['group'] for v in plan.values()});assert len(G)==112
variants='mask drop scene hard density support adaptive blend attenuate'.split()
methods='A CACstar DualSup'.split()
bins=['10-20','20-40','40-60','60-75','all']
X=np.zeros((112,5,3,9,9,4),dtype=np.int64)
C=np.zeros((112,9,4),dtype=np.int64)
F=np.zeros((112,9,9,4),dtype=np.int64)
seen=[set() for _ in bins];nums=np.zeros(5,dtype=int)
data={}
def read(k):
 blob=receipt(manifest[k]);assert blob==(d/(k+'.json')).read_bytes()
 return k,json.loads(blob)
with cf.ThreadPoolExecutor(10) as pool:
 for k,item in pool.map(read,plan):
  data[k]=item
  assert item['group']==plan[k]['group']
  ix=G.index(item['group'])
  C[ix]+=item['clear'];F[ix]+=item['false']
  old=json.loads((Path('idea224_mask')/(k+'.json')).read_bytes())
  for u,orig in zip(item['pairs'],old,strict=True):
   assert (u['cloud'],u['clear'],u['season'])==(orig['cloud'],orig['clear'],orig['season'])
   a=np.array([u['cloudy'],u['covered']])
   for j,z in enumerate(['cloudy','covered']):
    assert np.array_equal(a[j,:2],np.array(orig[z])[:,1:3].swapaxes(0,1))
    assert np.ptp(a[j,:,:,3])==0 and np.ptp(a[j,:,:,0]+a[j,:,:,2])==0
   ext=a[0]-a[1]; assert (ext>=0).all()
   assert np.all(ext[[3,4,5,6,7]]==ext[0]) and np.array_equal(a[1,3],a[1,1])
   for h in [np.searchsorted([.2,.4,.6],u['frac'],side='right'),4]:
    seen[h].add(k);nums[h]+=1;X[ix,h]+=np.stack([a[0],a[1],ext])
assert nums[4]==814 and C[:,:,3].sum(0)[0]==224*264*264
w=np.vstack([np.ones((1,len(G))),np.random.default_rng(13).multinomial(len(G),[1/len(G)]*len(G),size=5000)]).astype(float)
def scores(arr):
 d=(w@arr.reshape(len(G),-1)).reshape(len(w),-1,3,3,4)
 t,fp,fn,n=np.moveaxis(d,-1,0)
 f1=200*t/(2*t+fp+fn)
 return f1.mean(2),f1[0],(100*t[0]/(t[0]+fp[0])).mean(1),(100*t[0]/(t[0]+fn[0])).mean(1)
def stat(x):
 return np.r_[x[0],np.percentile(x[1:],[2.5,97.5])]
tables={}
def table(name,cols):
 f=io.StringIO();tables[name]=f;out=csv.writer(f);out.writerow(cols.split());return out.writerow
write=table('scores.csv','cloud_pct sites pairs region variant model seed13 seed14 seed15 mean precision recall delta_vs_DualSup_mask low high')
contrast=table('comparisons.csv','cloud_pct region lhs rhs delta_pp low high')
lines=[]
for h,level in enumerate(bins):
 for j,z in enumerate(['cloudy','covered','outside']):
  m,f,pr,rc=scores(X[:,h,j])
  for vi,v in enumerate(variants):
   for mi,name in enumerate(methods):
    diff=stat(m[:,vi,mi]-m[:,0,2])
    write([level,len(seen[h]),nums[h],z,v,name,*f[vi,:,mi],m[0,vi,mi],pr[vi,mi],rc[vi,mi],*diff])
   if h==4 and (j<2 or v in ['adaptive','mask']):
    lines.append('%s %s DualSup %.4f seeds %s diff %s'%(z,v,m[0,vi,2],f[vi,:,2].round(3),diff.round(4)))
  for a,bx in [(6,0),(6,3),(6,4),(6,5),(3,0),(4,0),(5,0)]:
   diff=stat(m[:,a,2]-m[:,bx,2])
   contrast([level,z,variants[a],variants[bx],*diff])
   if (a,bx)==(6,0) or (h==4 and (a,bx)==(6,3)):
    lines.append(f'{level} {z} {variants[a]} minus {variants[bx]} {diff.round(4)}')
m,f,pr,rc=scores(C)
lines.append('clean A CAC DualSup '+str(m[0,0].round(5)))
write=table('clear.csv','condition variant model seed13 seed14 seed15 mean diff_vs_A low high diff_vs_DualSup low high')
for i,name in enumerate(methods):
 write(['clear','native',name,*f[0,:,i],m[0,0,i],*stat(m[:,0,i]-m[:,0,0]),*stat(m[:,0,i]-m[:,0,2])])
write(['clear','adaptive','A_fallback',*f[0,:,0],m[0,0,0],0,0,0,*stat(m[:,0,0]-m[:,0,2])])
fs,ff,_,_=scores(F)
for j,v in enumerate(variants):
 for i,name in enumerate(methods):
  write(['false_cloud',v,name,*ff[j,:,i],fs[0,j,i],*stat(fs[:,j,i]-m[:,0,0]),*stat(fs[:,j,i]-m[:,0,2])])
 if j in (0,3,6):lines.append('false '+v+' DualSup '+str(round(fs[0,j,2],4))+' vs A '+str(stat(fs[:,j,2]-m[:,0,0]).round(4)))
print('\n'.join(lines),flush=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for name,fio in tables.items():z.writestr(name,fio.getvalue().encode('utf-8-sig'))
 z.writestr('summary.txt','\n'.join(lines));z.writestr('receipts.json',json.dumps(manifest))
 z.writestr('counts.json',json.dumps(data));z.write(Path(__file__),'report_adapt224.py')
 for k in ['protocol.md','weights.json','plan.json','adapt224.py','eu_eval.py','six_eval.py','done.json']:z.write(d/k,k)
assert zipfile.ZipFile(buf).testzip() is None
result=put('adaptive224.zip',buf.getvalue())
(d/'adaptive224.zip').write_bytes(buf.getvalue())
(d/'report_receipt.json').write_text(json.dumps(result))
print('VERIFIED',result,flush=True)
