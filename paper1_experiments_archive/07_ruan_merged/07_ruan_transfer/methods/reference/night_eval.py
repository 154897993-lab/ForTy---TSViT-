import night_plan as p
from night_plan import np,json,N,plans,src,test,extra
import six_eval as e
from pathlib import Path
import sys,time,traceback
outdir=N/'out';outdir.mkdir(exist_ok=True)
def run(r):
 path=outdir/(r+'.csv')
 if path.exists():return
 a=json.loads((plans/(r+'.json')).read_text())
 assert a['roi']==r and a['group']==p.group(r)
 out=e.new()
 if not a['obs']:return e.save(out,path)
 with np.load(src(r)) as f:y,x,c,s,d=[f[k] for k in ('y','x','c','s','dates')]
 h,w=y.shape
 v=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
 clean=v&(c==0)
 def part(i,k,mask=False):
  assert int(d[i][4:6])%12//3==k
  b=e.norm(x[i],k)
  return b*((c[i]==0)&(s[i]<20)&(x[i]!=0).any(0) if mask else (x[i]!=0).any(0))
 base=np.zeros((4,10,h,w),np.float32)
 for k,i in enumerate(a['base']):
  if i!=None:base[k]=part(i,k,True)
 def pred(batch):
  for l in range(0,len(batch),8):
   z=e.predict(np.stack([e.pad(b.reshape(40,h,w)) for b in batch[l:l+8]]))[:,:,:h,:w]
   for q in range(z.shape[1]):yield z[:,q]
 def add(key,z,mask):e.counts(out,tuple(key.split('/')),z,y,mask)
 ids=sorted(set(i for i,date,k,b,f,j,seen in a['obs'])|{j for i,date,k,b,f,j,seen in a['obs'] if j!=None})
 def image(i):
  k=int(d[i][4:6])%12//3
  q=base.copy();q[k]=part(i,k);return q
 results={}
 for start in range(0,len(ids),8):
  chunk=ids[start:start+8]
  results.update(zip(chunk,pred([image(i) for i in chunk])))
 for i,date,k,b,f,j,seen in a['obs']:
  assert d[i]==date
  z=results[i]
  for sub,mask in [('all',v[i]),('clear',clean[i]),('cloud',v[i]&(c[i]>=60))]:
   add('cover/'+str(b)+'/'+sub,z,mask)
   add('overall/'+('cloudy' if b else 'sunny')+'/'+sub,z,mask)
   if not seen:add('newdate/'+('cloudy' if b else 'sunny')+'/'+sub,z,mask)
  if b and j!=None:
   common=v[i]&clean[j]
   for sub,mask in [('all',common),('cloud',common&(c[i]>=60)),('clear',common&(c[i]==0))]:
    for name,q in [('ref',results[j]),('real',z)]:
     add('pair/'+name+'/'+sub,q,mask)
     if sub=='cloud':add('pairbin/'+str(b)+'/'+name,q,mask)
 if None not in a['base']:
  ids=a['base']
  mask=clean[ids].all(0)
  if mask.any():
   raw=np.stack([part(i,k) for k,i in enumerate(ids)])
   for code,z in enumerate(pred(e.variants(raw)),1):
    add('season/'+str(code)+'/matched',z,mask)
    add('season_count/'+str(code.bit_count())+'/pooled',z,mask)
 if all(a['multi']):
  cloudy=[q[0] for q in a['multi']];sun=[q[1] for q in a['multi']]
  common=clean[sun].all(0)&v[cloudy].all(0)
  if common.any():
   left=np.stack([part(i,k) for k,i in enumerate(sun)])
   right=np.stack([part(i,k) for k,i in enumerate(cloudy)])
   switches=np.arange(16)[:,None]>>np.arange(4)&1
   def mix(t):return np.where(t[:,None,None,None],right,left)
   for start in (0,8):
    for code,z in enumerate(pred([mix(t) for t in switches[start:start+8]]),start):
     if not code:anchor=z
     level=str(code.bit_count())
     hits=((c[cloudy]>=60)&switches[code,:,None,None].astype(bool)).sum(0)
     add('multi_combo/'+str(code)+'/all',z,common)
     add('multi/'+level+'/all',z,common)
     for sub,mask in [('any',hits>0),('once',hits==1),('repeat',hits>=2),('none',hits==0)]:
      add('multi/'+level+'/'+sub,z,common&mask)
      add('anchor/'+level+'/'+sub,anchor,common&mask)
 e.save(out,path)
if __name__=='__main__':
 todo=test+sorted(extra)
 if '--check' in sys.argv:
  todo=[next(r for r in test if all(json.loads((plans/(r+'.json')).read_text())['multi']))]
 errors=[]
 for i,r in enumerate(todo):
  try:
   if not (plans/(r+'.json')).exists():
    if not src(r).exists():raise ValueError('source unavailable')
    p.plan(r)
   run(r)
  except Exception:
   traceback.print_exc();errors.append(r)
  if i%10==0:print(time.strftime('%FT%T'),'NIGHT',i+1,len(todo),'errors',len(errors),flush=True)
 assert not errors,errors
 print('NIGHT_EVAL_DONE',len(todo))
