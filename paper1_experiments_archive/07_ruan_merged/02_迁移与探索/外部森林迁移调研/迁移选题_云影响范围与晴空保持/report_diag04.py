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
d=Path('idea224_diag04');p=base+d.name+'/'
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


k0='0034392'
p5=p.replace('04/','05/')
dev=json.loads(get(p+'dev.json'))
assert len(dev)==224 and k0 not in dev
assert get(p+'weights.json')==get(base+'idea224_factor03b/weights.json')
def readpack(pref):
 payload={}
 for tag in ('case_ready','dev_ready'):
  m=json.loads(get(pref+tag+'.json'))
  assert m['weights']==sha(get(pref+'weights.json')) and m['protocol']==sha(get(pref+'protocol.txt'))
  assert m['rows']==(dev if tag=='dev_ready' else json.loads(get(pref+'case.json')))
  def fetch(item):
   k,rr=item
   key,n,h,et,rid=rr
   assert key==pref+'counts/'+k+'.json' and rid
   v=get(key);assert n==len(v) and sha(v)==h
   return k,json.loads(v)
  with cf.ThreadPoolExecutor(10) as pool:payload.update(dict(pool.map(fetch,m['receipts'].items())))
 assert set(payload)==set(dev)|{k0}
 return payload
def fscore(x):
 t,fp,fn,n=np.moveaxis(np.array(x),-1,0)
 with np.errstate(invalid='ignore',divide='ignore'):return (200*t/(2*t+fp+fn)).mean(-1)
def ss(x):return np.round(x,4).tolist()
def score(items,name):return fscore(np.sum([u[name] for u in items],0))
def rows(data,case):return [v for k,x in data.items() if (k==k0)==case for v in x['events']]
def report(inside,edge=None):
 buf=io.BytesIO();lines=[];files={}
 def table(name,header):
  f=io.StringIO();files[name]=f;wr=csv.writer(f);wr.writerow(header.split());return wr.writerow
 def msg(*args):lines.append(' '.join(map(str,args)))
 write=table('inside.csv','cohort condition n DualSup A CACstar D2A D2C D2AC full000 full101 full111 inside000 inside111')
 falls=table('matched.csv','cohort condition n remove_winter_D remove_winter_fusion remove_spring_D remove_spring_fusion remove_summer_D remove_summer_fusion remove_fall_D remove_fall_fusion')
 arms=table('case_flips.csv','day arm TP_lost TP_gained FP_removed FP_added')
 msg('Inside columns D, A, C, 2D+A, 2D+C, 2D+A+C. All six use the same missing season. Each date is one observation, counts are pooled within seed before averaging F1.')
 msg('Season drops, same mask and stack, rows winter spring summer fall, columns D and fusion.')
 for case in (True,False):
  group='case' if case else 'dev'
  obs=rows(inside,case)
  subsets=[('all',obs)]+([(v['day'],[v]) for v in obs] if case else [(q,[v for v in obs if v['season']==i]) for i,q in enumerate(['winter','spring','summer','fall'])])
  for name,selected in subsets:
   if not selected:continue
   v=score(selected,'cloud');a=score(selected,'full');i=score(selected,'inside')
   dr=score(selected,'season_drop')
   write([group,name,len(selected),*v,*a[[1,6,8]],*i[[1,8]]])
   falls([group,name,len(selected),*dr.flatten()])
   msg(group,name,len(selected),'cloud',ss(v),'drops',ss(dr))
   if case:
    for t in selected:
     if name=='all':continue
     for method,flips in zip(['D','A','C','2D+A','2D+C','2D+A+C'],np.array(t['changes']).sum(1)):arms([name,method,*flips])
     assert sum(t['oppose'])==t['n_lost']==sum(t['loss_dates'])
     assert t['evidence']>=.15
     msg('losses by seed',t['loss_dates'],'opposing both,A only,C only',t['oppose'],'paired reference restored',t['restored'],'ref',ss(fscore(t['ref'])))
  if not case:
   for h in ['season_drop','cloud']:
    X=np.array([np.sum([v[h] for v in inside[k]['events']],0) for k in sorted(dev)])
    q=fscore(X)
    if h=='season_drop':
     msg('summer removal worst at sites, D, fusion',((q[:,2]<q[:,[0,1,3]].min(1))).sum(0).tolist(),'of',len(q))
    else:
     msg('fusion better vs D',sum(q[:,5]>q[:,0]),'worse',sum(q[:,5]<q[:,0]))

 if edge:
  msg('Outside attenuation, radii 0 3 10 20 pixels, only observations with gate active. Distance bands outside mask in pixels: 1-3, 4-10, 11-20, >20, Chebyshev. FP removed positive.')
  w=table('outside.csv','cohort subset n r0 r3 r10 r20')
  w2=table('outside_flips.csv','date_or_group distance_bin lost_TP gained_TP removed_FP added_FP')
  for k in edge:
   assert [t['day'] for t in edge[k]['events']]==[t['day'] for t in inside[k]['events'] if t['evidence']>=.15]
  for case in (True,False):
   obs=rows(edge,case)
   for h,selected in [('case' if case else 'dev',obs)]+([(v['day'],[v]) for v in obs] if case else []):
    all_counts=np.sum([np.array(v['outside'])+np.array(v['inside']) for v in selected],0)
    vals=fscore(all_counts)
    flips=np.sum([np.array(v['bands']) for v in selected],axis=(0,3))[:,2]
    w(['case' if case else 'dev',h,len(selected),*vals])
    for j,z in enumerate(flips):w2([h,j,*z])
    msg(h,len(selected),'full',ss(vals),'bands',flips.tolist())
 text='\n'.join(lines)
 print(text,flush=True)
 ver='diagnosis_full' if edge else 'diagnosis_inside'
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
  for name,f in files.items():z.writestr(name,f.getvalue().encode('utf-8-sig'))
  z.writestr('summary.txt',text)
  z.write(Path(__file__),'report_diag04.py')
  for pref,src,obj in [(p,'diag04',inside),(p5,'diag05',edge)]:
   if obj is None:continue
   z.writestr(src+'/counts.json',json.dumps(obj))
   for name in [src+'.py','dev_ready.json','case_ready.json','protocol.txt','weights.json','eu_eval.py','six_eval.py','factor03b.py']:
    z.writestr(src+'/'+name,get(pref+name))
 assert zipfile.ZipFile(buf).testzip() is None
 rr=put(ver+'.zip',buf.getvalue());assert receipt(rr)==buf.getvalue()
 put(ver+'_receipt.json',json.dumps(rr).encode())
 (d/(ver+'.txt')).write_text(text)
 print('VERIFIED',rr,flush=True)
def waitfor(name):
 while not Path('idea224_'+name+'/dev_ready.json').exists():
  if 'Traceback' in Path(name+'.log').read_text().split('FROZEN')[-1]:raise RuntimeError(name)
  time.sleep(5)
waitfor('diag04')
inside=readpack(p)
if not (d/'diagnosis_inside.txt').exists():report(inside)
waitfor('diag05')
report(inside,readpack(p5))
