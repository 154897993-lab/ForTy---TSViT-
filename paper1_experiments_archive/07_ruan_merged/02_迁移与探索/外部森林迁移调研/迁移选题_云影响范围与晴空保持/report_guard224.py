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
d=Path('idea224_adapt02');p=base+d.name+'/'
lock=open(d/'summary.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (d/'done.json').exists():
 if 'Traceback' in Path('guard224.log').read_text().split('FROZEN')[-1]:raise RuntimeError('verify adapt224.log')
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

variants='A mask hard single same ungated guardHard area vote mixed primary'.split()
sub=['box','scatter','shape','smallfalse','smalltrue']
parts=['full','inside','outside']
bins=['10-20','20-40','40-60','60-75']
S=['real']+bins+sub
X=np.zeros((len(G),len(S),3,len(variants),3,4),np.int64)
C=np.zeros((len(G),3,3,4),np.int64)
gate=collections.defaultdict(list)
data={}
tables={}
def table(name,cols):
 f=io.StringIO();tables[name]=f;wr=csv.writer(f);wr.writerow(cols.split());return wr.writerow
detail=table('observations.csv','id block condition day cloud_fraction blue_support active')
def read(k):
 blob=receipt(manifest[k]);assert blob==(d/(k+'.json')).read_bytes()
 return k,json.loads(blob)
with cf.ThreadPoolExecutor(8) as pool:
 for k,it in pool.map(read,plan):
  data[k]=it;block=plan[k]['group'];ix=G.index(block)
  assert block==it['group'] and len(it['pairs'])==len(plan[k]['rows'])
  C[ix]+=np.array(it['clean']).reshape(3,3,4)
  for name,obs in [('real',u) for u in it['pairs']]+[(n,it[n]) for n in sub]:
   arr=np.array([obs['full'],obs['inside']])
   ext=arr[0]-arr[1]
   assert (ext>=0).all() and np.array_equal(ext[1],ext[2])
   chosen=obs['evidence']>=.15
   assert np.array_equal(arr[:,-1],arr[:,5 if chosen else 0])
   if name in ['box','scatter']:assert np.array_equal(arr[0,0],np.array(it['clean'])[::3])
   if name in ['box','scatter','smallfalse','smalltrue']:assert arr[1,0,0,3]==676
   for r in arr:
    assert np.ptp(r[:,:,3])==0 and np.ptp(r[:,:,0]+r[:,:,2])==0
   detail([k,block,name,obs.get('cloud',''),obs['frac'],obs['evidence'],int(chosen)])
   for h in [name]+([bins[np.searchsorted([.2,.4,.6],obs['frac'],side='right')]] if name=='real' else []):
    X[ix,S.index(h)]+=np.concatenate([arr,ext[None]])
    gate[h].append(chosen)
assert len(gate['real'])==814
weights=np.vstack([np.ones((1,len(G))),np.random.default_rng(13).multinomial(len(G),[1/len(G)]*len(G),size=5000)]).astype(float)
def scores(arr):
 a=(weights@arr.reshape(len(G),-1)).reshape(len(weights),-1,3,4)
 t,p,n,v=np.moveaxis(a,-1,0)
 with np.errstate(divide='ignore',invalid='ignore'):
  f=200*t/(2*t+p+n)
  pr=(100*t[0]/(t[0]+p[0])).mean(-1);rc=(100*t[0]/(t[0]+n[0])).mean(-1)
 return f.mean(-1),f[0],pr,rc
def diff(v):
 assert np.isfinite(v).sum()>4750
 return np.r_[v[0],np.nanpercentile(v[1:],[2.5,97.5])]
write=table('scores.csv','condition region method Nobs triggers seed13 seed14 seed15 F1 precision recall diff_hard lo_h hi_h diff_A lo_A hi_A')
compare=table('paired.csv','condition region method reference change_pp lo95 hi95')
lines=[]
summary,fs,_,_=scores(C.swapaxes(1,2))
lines.append('Clean A CAC DualSup '+str(summary[0].round(5))+' primary=A by rule')
for i,name in enumerate(['A','CAC','DualSup','primary']):
 j=i%3
 write(['clean','full',name,224,0,*fs[j],summary[0,j],'','',*diff(summary[:,j]-summary[:,2]),*diff(summary[:,j]-summary[:,0])])
for h,condition in enumerate(S):
 lines.append(f'{condition}: {sum(gate[condition])}/{len(gate[condition])} active')
 for j,region in enumerate(parts):
  m,f,pr,rc=scores(X[:,h,j])
  if condition=='real' and j<2:
   assert abs(m[0,2]-[85.98912588,84.72458419][j])<1e-5
  for z,name in enumerate(variants):
   dh=diff(m[:,z]-m[:,2]);da=diff(m[:,z]-m[:,0])
   write([condition,region,name,len(gate[condition]),sum(gate[condition]),*f[z],m[0,z],pr[z],rc[z],*dh,*da])
   if condition=='real' and (j<2 or name in ['primary','hard']):lines.append(f'{region} {name} {m[0,z]:.4f} {f[z].round(3)} vs hard {dh.round(4)}')
  for u,v in [(10,2),(10,0),(10,4),(10,5),(10,7),(10,3),(10,8),(10,9),(3,2),(4,2),(5,4),(6,2),(9,2)]:
   delta=diff(m[:,u]-m[:,v])
   compare([condition,region,variants[u],variants[v],*delta])
   if condition=='real' and j<2 and u==10 and v in (4,5,9):lines.append(f'{region} primary vs {variants[v]} {delta.round(4)}')
  if (h!=0 and j==0) or (condition in bins+['smalltrue'] and j==1):
   lines.append(f'{region} A hard area primary {m[0,[0,2,7,10]].round(4)} primary vs hard {diff(m[:,10]-m[:,2]).round(4)} vs A {diff(m[:,10]-m[:,0]).round(4)}')
print('\n'.join(lines),flush=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
 for name,fio in tables.items():z.writestr(name,fio.getvalue().encode('utf-8-sig'))
 z.writestr('summary.txt','\n'.join(lines));z.writestr('receipts.json',json.dumps(manifest))
 z.writestr('counts.json',json.dumps(data));z.write(Path(__file__),'report_guard224.py')
 for k in ['protocol.md','weights.json','plan.json','guard224.py','eu_eval.py','six_eval.py','done.json']:z.write(d/k,k)
assert zipfile.ZipFile(buf).testzip() is None
result=put('guard224.zip',buf.getvalue())
(d/'guard224.zip').write_bytes(buf.getvalue())
(d/'report_receipt.json').write_text(json.dumps(result))
print('VERIFIED',result,flush=True)
