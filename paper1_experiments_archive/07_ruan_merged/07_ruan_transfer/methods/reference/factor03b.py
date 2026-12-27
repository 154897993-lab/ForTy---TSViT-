"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_factor03b';out.mkdir(exist_ok=True)
lock=open(out/'gpu.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=root/'idea224_mask'
sites=json.loads((old/'plan.json').read_bytes())
ps=json.load(open('strict_main_final/plan.json'))
order=list(json.load(open('zero_v1/weights.json')))
import eu_eval as e
torch=e.E.torch
torch.set_num_threads(1)
e.out=out
assert e.sha((old/'plan.json').read_bytes())=='fbb18f789ee585941a033f7ba33dff249590720db9a9ae956ab0ad7a2302aaf8'
assert e.sha('\n'.join(sorted(sites)).encode())=='25759b588fd0dee57ac0ce97a5c5fae65c30053235d2a0890f2b46c59089d47e'
assert sum(len(x['rows']) for x in sites.values())==814 and sum(len(x['inputs']) for x in sites.values())==1710
assert order==e.names==[name+str(seed) for seed in [13,14,15] for name in ['A','CACstar','DualSup']]
weights=(root/'zero_v1/weights.json').read_bytes()
for k,(p,h,_,_) in json.loads(weights).items():
 assert e.sha(Path(p).read_bytes())==h and not e.E.M[k].training
 e.E.M[k].requires_grad_(False)
assert len(set(v[1] for v in json.loads(weights).values()))==9
def js(obj):return json.dumps(obj,sort_keys=True).encode()
def atomic(path,b):
 tmp=path.with_suffix('.part')
 tmp.write_bytes(b);tmp.replace(path)
plan=js(sites)
for name,buf in [('dev.json',plan),('weights.json',weights),('factor03b.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
 if (out/name).exists():assert (out/name).read_bytes()==buf
 atomic(out/name,buf);e.put(name,buf)
print('FROZEN',e.sha(plan),torch.cuda.get_device_name(),flush=True)

offs={}
for k,r in sites.items():
 meta=json.loads(((root/('strict_main_final' if k in ps else 'strict_main_with_gcs'))/(k+'.json')).read_bytes())
 for d,(_,_,url) in r['inputs'].items():
  h=meta['offsets'][d];assert offs.setdefault(url,h)==h
e.offset=lambda url:offs[url]
def fetch(k):
 for attempt in range(3):
  try:return e.load(sites[k])
  except Exception:
   if attempt==2:raise
   time.sleep(3)


protocol="""冻结方案 03：模型融合 F、季节选择 S、光谱保护 G，三因素各开关共 8 组。顺序 FSG。
固定旧 224 为开发，补筛 467 中合格且不在旧清单的所有地块为验证，按地块去重，另报一度空间块无交集子集。不得因结果排除样本。新地块仅供本方案外推检查，不声称数据集完全独立。只读原始九份权重，3 种子分开算森林正类 F1 后平均，SCL 8/9/10，四季单季有云，10–75%，固定标签和归一化。
000=DualSup 简单分区，云内 D 忽略整季，云外 M 仅抹去云像素。F=同种子 A、CAC*、DualSup 以 1:1:2 融合 tanh(森林与非森林最大 logit 差/2)。S=云外 M 改为按 21x21 邻域云量线性衰减当前季，云内始终 D，所以 S 不应直接改变云内分数。G=标云像素中蓝波段>0.14 且较另三季中位数高>0.06 的占比不足 15% 时退回 A。111=上轮主方案。无云业务分支统一走 A，同时另报不走此分支时 DualSup 与融合原始晴空分数，避免把规则保底解释成模型提升。模拟 26x26 假云、套用真实云形状、离散误报、同面积小块有/无云压力测试沿用前轮。
主比较 111-000 的有云全图与云区；111-100 检验固定融合下增量；111-011,111-101,111-110 分别去 F,S,G。报告三主效应（另两因素各水平等权的配对差），F×S 交互及各开关简单效应。晴空误报相对 A 容忍下限 −0.5 pp。按一度空间块配对重抽 5000 次，随机种子 13，少于十块不报区间，探索性未做多重比较校正。不以单地块证明泛化。"""
atomic(out/'protocol.md',protocol.encode());e.put('protocol.md',protocol.encode())
variants=['A']+[format(n,'03b') for n in range(8)]
def density(c):
 z=np.pad(c.astype(np.int32),10,mode='constant')
 def box(z):
  s=np.pad(z,((1,0),(1,0))).cumsum(0).cumsum(1)
  return s[21:,21:]-s[:-21,21:]-s[21:,:-21]+s[:-21,:-21]
 return (box(z)/box(np.pad(np.ones_like(c,dtype=np.int32),10))).astype(np.float32)
@torch.inference_mode()
def margins(batch):
 x=torch.from_numpy(np.stack([e.E.pad(x.reshape(40,264,264)) for x in batch])).cuda()
 vals=[]
 for net in e.E.M.values():
  z=net(x)[:,:,:264,:264]
  vals.append(z[:,:2].amax(1)-z[:,2:].amax(1))
 score=torch.stack(vals,1).cpu().numpy()
 assert np.isfinite(score).all()
 return score
def counts(z,t,mask=None):
 if mask is not None:z=z[...,mask];t=t[mask]
 else:z=z.reshape(*z.shape[:-2],-1);t=t.ravel()
 tp=(z&t).sum(-1)
 return np.stack([tp,z.sum(-1)-tp,t.sum()-tp,np.full_like(tp,t.size)],-1)

def fuse(x):
 m=np.tanh(x*.5)
 return (m[0::3]+m[1::3]+2*m[2::3])>=0
def choose(x,i,c):
 assert c.any()
 blue=np.stack([x[h,0]*e.E.sd[h,0]+e.E.mu[h,0] for h in range(4)])
 middle=np.median(np.delete(blue,i,axis=0),axis=0)
 evidence=float(np.mean((blue[i,c]>.14)&(blue[i,c]-middle[c]>.06)))
 d=density(c)
 batch=np.repeat(x[None],4,axis=0)
 batch[1,i,:,c]=0;batch[2,i]=0
 batch[3]=batch[1];batch[3,i]*=(1-d)[None]
 raw,M,D,T=margins(batch)
 A=raw[::3]>=0
 h=np.where(c,D,M);v=np.where(c,D,T)
 hard=h[2::3]>=0
 combined=fuse(v)
 ok=evidence>=.15
 result=[A]
 for z in range(8):
  pred=v if z&2 else h
  pred=fuse(pred) if z&4 else pred[2::3]>=0
  result.append(A if z&1 and not ok else pred)
 return np.stack(result),evidence,raw
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];base=[row['clear'][s] for s in e.K]
 test=None
 if k in dev:
  path=root/'idea224_adapt02'/(k+'.json')
  assert e.sha(path.read_bytes())==json.loads(path.with_suffix('.receipt').read_bytes())[2]
  test=json.loads(path.read_bytes())
 def check(obj,prior):
  for part in ['full','inside']:
   assert np.array_equal(np.array(obj[part])[[0,1,2,3,5,7,8]],np.array(prior[part])[[0,2,6,3,4,5,10]]),(k,part)
 t=y>0
 x=np.stack([ims[d] for d in base])
 assert all(np.isin(masks[d],[4,5,6]).all() for d in base)
 def evaluate(img,season,c):
  pred,ev,raw=choose(img,season,c)
  return dict(evidence=ev,frac=float(c.mean()),full=counts(pred,t).tolist(),inside=counts(pred,t,c).tolist()),raw
 rng=np.random.default_rng(13000+int(k))
 r,j=rng.integers(0,239,2);seas=int(rng.integers(4))
 false=np.zeros(t.shape,bool);false[r:r+26,j:j+26]=True
 obj,clear=evaluate(x,seas,false)
 fresh=counts(clear>=0,t)
 legacy=np.array(json.loads((root/('strict_main_final' if k in ps else 'strict_main_with_gcs')/(k+'.json')).read_bytes())['metrics']['clear'])
 assert np.array_equal(fresh[...,3],legacy[...,3]) and np.array_equal(fresh[...,0]+fresh[...,2],legacy[...,0]+legacy[...,2])
 if test:assert np.array_equal(fresh,test['clean'])
 else:
  with torch.inference_mode():
   ref=e.E.predict(np.stack([e.E.pad(x.reshape(40,264,264))]*4))[:,0,:264,:264]
  assert np.array_equal(clear>=0,ref)

 rec=dict(legacy_delta=(fresh-legacy).tolist(),group=row['group'],clean=fresh.tolist(),fused=counts(fuse(clear),t).tolist(),box=obj,pairs=[])
 z=np.zeros_like(false);z.ravel()[rng.choice(z.size,676,replace=False)]=True
 rec['scatter']=evaluate(x,seas,z)[0]
 for number,u in enumerate(sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud']))):
  i=e.K.index(u['season']);c=np.isin(masks[u['cloud']],[8,9,10])
  assert .1<=c.mean()<=.75 and np.isin(masks[u['clear']],[4,5,6]).all()
  q=x.copy();q[i]=ims[u['cloud']]
  info,_=evaluate(q,i,c)
  if test:
   o=test['pairs'][number]
   assert o['cloud']==u['cloud'] and o['clear']==u['clear'] and i==o['season']
   check(info,o)
  if not rec['pairs']:
   clean=x.copy();clean[i]=ims[u['clear']]
   rec['shape']=evaluate(clean,i,c)[0]
   pos=np.flatnonzero(c);pt=rng.choice(pos)
   dist=(pos//264-pt//264)**2+(pos%264-pt%264)**2
   small=np.zeros_like(false);small.ravel()[pos[np.argsort(dist,kind='stable')[:676]]]=True
   rec['smallfalse']=evaluate(clean,i,small)[0]
   insert=clean.copy();insert[i,:,small]=q[i,:,small]
   rec['smalltrue']=evaluate(insert,i,small)[0]
  info.update(season=i,cloud=u['cloud'],clear=u['clear'])
  rec['pairs'].append(info)
 if test:
  for n in ['box','shape','scatter','smalltrue','smallfalse']:check(rec[n],test[n])
 return js(rec)
def save(k,buf):
 for a in range(3):
  try:
   rr=e.put('counts/'+k+'.json',buf)
   assert e.sha(e.s3.get_object(Bucket=e.B,Key=rr[0])['Body'].read())==rr[2]
   atomic(out/(k+'.json'),buf);atomic(out/(k+'.receipt'),js(rr))
   print('GUARD',k,len(sites[k]['rows']),time.strftime('%H:%M:%S'),flush=True)
   return
  except Exception:
   if a==2:raise
   time.sleep(2)
dev=set(sites)
todo467=set(json.loads((root/'todo467.json').read_bytes()))
def batch(keys):
 todo=[k for k in keys if not (out/(k+'.receipt')).exists()]
 
 with cf.ThreadPoolExecutor(3) as reader,cf.ThreadPoolExecutor(2) as writer:
  jobs={};writes=[]
  for j,k in enumerate(todo):
   for s in todo[j:j+4]:
    if s not in jobs:jobs[s]=reader.submit(fetch,s)
   if len(writes)>=3:writes.pop(0).result()
   writes.append(writer.submit(save,k,run(k,jobs.pop(k).result())))
  for w in writes:w.result()
def finish(cohort,keys):
 assert len(keys)==len(set(keys))>0
 obj={'rows':{k:sites[k] for k in keys},'receipts':{k:json.loads((out/(k+'.receipt')).read_bytes()) for k in keys},'weights':e.sha(weights),'protocol':e.sha(protocol.encode())}
 b=js(obj)
 name=cohort+'.json'
 if not (out/name).exists() or (out/name).read_bytes()!=b:
  print('READY',cohort,len(keys),e.put(name,b),flush=True)
  atomic(out/name,b)
def update():
 extra={}
 for line in (root/'strict_main_gcs/progress.jsonl').read_text().splitlines():
  if not line.endswith(']'):continue
  k,status,r,*_=json.loads(line)
  if status=='ok' and k not in dev:
   assert k in todo467
   extra[k]=r
 for k,r in extra.items():
  if k in sites:continue
  src=root/'strict_main_with_gcs'/(k+'.json')
  if not src.exists():continue
  meta=json.loads(src.read_bytes())
  assert meta['group']==r['group']
  for day,(_,_,url) in r['inputs'].items():
   h=meta['offsets'][day];assert offs.setdefault(url,h)==h
  sites[k]=r
 hold=sorted(set(sites)-dev)
 if hold:
  batch(hold)
  finish('new',hold)
 return len(hold)==len(extra)
update()
batch(sorted(dev))
finish('development',sorted(dev))
while True:
 done=(root/'strict_main_gcs/scan_complete.json').is_file()
 if update() and done:break
 time.sleep(35)
atomic(out/'finished.txt',b'OK')
print('COMPLETE',flush=True)
