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
d=Path('idea224_factor03b');p=base+d.name+'/'
lock=open(d/'summary.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def receipt(rr):
 key,n,h,etag,rid=rr
 assert key.startswith(p) and rid
 v=get(key);assert n==len(v) and sha(v)==h
 return v
def put(name,blob):
 r=s.put_object(Bucket=b,Key=p+name,Body=blob,Metadata={'sha256':sha(blob)})
 assert get(p+name)==blob
 return [p+name,len(blob),sha(blob),r['ETag'],r['ResponseMetadata']['RequestId']]

dev=json.loads(get(p+'dev.json'))
assert len(dev)==224 and get(p+'weights.json')==get(base+'idea224_mask/weights.json')
oldgroups={r['group'] for r in dev.values()}
arms=['A']+[format(i,'03b') for i in range(8)]
def make(tag,m):
 plan=m['rows']; manifest=m['receipts']
 assert set(plan)==set(manifest)
 assert m['weights']==sha(get(p+'weights.json')) and m['protocol']==sha(get(p+'protocol.md'))
 if tag=='development':assert plan==dev
 else:assert set(plan).isdisjoint(dev)
 def load(k):
  blob=receipt(manifest[k]);assert blob==(d/(k+'.json')).read_bytes()
  it=json.loads(blob);assert it['group']==plan[k]['group'] and len(it['pairs'])==len(plan[k]['rows'])
  return k,it
 with cf.ThreadPoolExecutor(8) as pool:data=dict(pool.map(load,plan))
 tables={}
 def table(name,header):
  f=io.StringIO();tables[name]=f;wr=csv.writer(f);wr.writerow(header.split());return wr.writerow
 write=table('scores.csv','set condition zone arm obs active F1 seed13 seed14 seed15')
 delta=table('contrasts.csv','set condition zone contrast diff_pp lo95 hi95 seed13 seed14 seed15')
 per=table('sites.csv','site group new_block images pairs legacy_max_count_delta cloud_triggers')
 lines=[]
 for k,r in data.items():
  per([k,r['group'],int(r['group'] not in oldgroups),len(plan[k]['inputs']),len(r['pairs']),np.abs(r['legacy_delta']).max(),sum(a['evidence']>=.15 for a in r['pairs'])])
 def report(label,keys):
  if not keys:return
  groups=sorted({data[k]['group'] for k in keys})
  B=len(groups)
  w=np.ones((1,B))
  if B>=10:w=np.vstack((w,np.random.default_rng(13).multinomial(B,[1/B]*B,size=5000)))
  lines.append(f'{label}: sites={len(keys)} blocks={B} images={sum(len(plan[k]["inputs"]) for k in keys)} pairs={sum(len(data[k]["pairs"]) for k in keys)}')
  for cond in ['clear','real','box','shape','scatter','smalltrue','smallfalse']:
   X=np.zeros((B,2,9,3,4),dtype=np.int64)
   n=active=0
   for k in keys:
    r=data[k];j=groups.index(r['group'])
    if cond=='clear':
     a=np.array(r['clean']).reshape(3,3,4).transpose(1,0,2)
     X[j,0,:5]=X[j,0,:5]+np.stack([*a,r['fused'],a[0]])
     n+=1
     continue
    for obs in (r['pairs'] if cond=='real' else [r[cond]]):
     x=np.array([obs['full'],obs['inside']]);n+=1
     ok=obs['evidence']>=.15;active+=ok
     assert np.all(x[0]>=x[1]) and x.shape==(2,9,3,4)
     assert np.all(x[:,:,:,3]==x[:,0:1,0:1,3]) and np.all(np.ptp(x[...,0]+x[...,2],axis=(1,2))==0)
     for l in [1,3,5,7]:assert np.array_equal(x[:,l+1],x[:,l if ok else 0])
     for l in [1,2,5,6]:assert np.array_equal(x[1,l],x[1,l+2])
     X[j]+=x
   for z,zone in enumerate(['full'] if cond=='clear' else ['full','inside','outside']):
    y=X[:,z] if z<2 else X[:,0]-X[:,1]
    t,f,g,v=np.moveaxis((w@y.reshape(B,-1)).reshape(len(w),9,3,4),-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):score=200*t/(2*t+f+g)
    names=['A','CACstar','DualSup','raw_fusion','route_A'] if cond=='clear' else arms
    for j,arm in enumerate(names):write([label,cond,zone,arm,n,active,score[0,j].mean(),*score[0,j]])
    show=(zone=='full' or cond=='real' and zone=='inside')
    if show:lines.append(f'{cond} {zone} {active}/{n} '+str(score[0,:len(names)].mean(-1).round(4).tolist()))
    def contrast(name,x):
     avg=x.mean(-1);ci=['','']
     if B>=10 and np.isfinite(avg[1:]).mean()>.95:ci=np.nanpercentile(avg[1:],[2.5,97.5])
     delta([label,cond,zone,name,avg[0],*ci,*x[0]])
     if cond=='real' and zone!='outside' and name in ['111-000','111-100','111-011','111-101','111-110','F','S','G','FxS']:
      lines.append(zone+' '+name+' '+str(np.round([avg[0],*ci] if B>=10 else [avg[0]],4).tolist()))
    if cond=='clear':
     for j in range(1,5):contrast(names[j]+'-A',score[:,j]-score[:,0])
     continue
    for i in range(1,9):
     for j in range(i):contrast(arms[i]+'-'+arms[j],score[:,i]-score[:,j])
    for bit,name in [(4,'F'),(2,'S'),(1,'G')]:
     values=[score[:,i+1+bit]-score[:,i+1] for i in range(8) if not (i&bit)]
     contrast(name,np.mean(values,axis=0))
    contrast('FxS',np.mean([score[:,7+i]-score[:,5+i]-score[:,3+i]+score[:,1+i] for i in [0,1]],axis=0))
 report(tag,list(plan))
 if tag=='new': report('new_blocks',[k for k in plan if plan[k]['group'] not in oldgroups])
 content='\n'.join(lines)
 print(content,flush=True)
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as zip:
  for name,f in tables.items():zip.writestr(name,f.getvalue().encode('utf-8-sig'))
  zip.writestr('summary.txt',content);zip.writestr('counts.json',json.dumps(data));zip.writestr('manifest.json',json.dumps(m))
  for name in ['factor03b.py','protocol.md','weights.json','eu_eval.py','six_eval.py']:zip.writestr(name,get(p+name))
  zip.write(Path(__file__),'report03.py')
 assert zipfile.ZipFile(buf).testzip() is None
 version=tag+'_'+str(len(plan))
 rr=put(version+'.zip',buf.getvalue())
 assert receipt(rr)==buf.getvalue()
 ss=json.dumps(rr).encode()
 put(version+'_receipt.json',ss)
 (d/(version+'.txt')).write_text(content)
 (d/(version+'.receipt')).write_bytes(ss)
 print('VERIFIED',rr,flush=True)
while True:
 done=(d/'finished.txt').exists()
 for tag in ['new','development']:
  path=d/(tag+'.json')
  if path.exists():
   m=json.loads(path.read_bytes())
   if not (d/(tag+'_'+str(len(m['rows']))+'.receipt')).exists():make(tag,m)
 if done:break
 time.sleep(12)
print('REPORT COMPLETE',flush=True)
