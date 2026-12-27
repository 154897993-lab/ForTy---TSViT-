"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_adapt02';out.mkdir(exist_ok=True)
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
for name,buf in [('plan.json',plan),('weights.json',weights),('guard224.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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


protocol="""# 224 地块探查 02 · 先锁定方案再取数
沿用 224 个地块、814 对晴云观测、三个种子各自运行，模型、归一化、SCL 8/9/10、森林正类 F1 与前轮一致。已探索样本，禁止当作独立盲测。无梯度，不改权重、统计量和标签，不引入配对晴图作为推理输入。
主规则 primary。无云走 A。否则检查被标云位置的蓝波段反射率，要求至少 15% 的位置同时高于 0.14 且比另外三季同位置中位数高 0.06。证据不足则整图退回原始 A。通过时云内使用去掉当前季的 D，云外用仅填平云像素后按 21×21 邻域云量连续衰减当前季的 T。各模型使用最大森林 logit 减最大非林 logit，取 tanh(margin/2) 后同种子 A、CAC*、DualSup 按 1:1:2 融合，零点为森林。无种子间投票。
主对照 hard 为 DualSup 云内 D，云外 M（仅填平云像素）。全晴同时列 A 和 DualSup，保护规则默认 A。same 为同模型预算的融合版硬分区。single 为 DualSup 单模型 D/T。ungated 为主方法移除光谱保护。guardHard 为仅给 hard 加保护。area 为小于 5% 则退回 A。vote 为三模型等票的 D/T。mixed 为仅云内三模型、云外单 DualSup T。主方案已预定，不从探索项中挑赢家。
真实云判据为云区和全图分别与 hard 配对比较，112 个一度空间块配对重采样 5000 次，种子 13。与 same 比较判断收益来自何处。误报相对 A 的非劣界为 −0.5 个百分点，检查区间下端。主压力测试复用上一轮 26×26 假云。另设等像素离散假云、真实掩膜套晴图。正对照从每地块首个晴云对的真实云掩膜中选取距随机云像素最近的 676 个云像素，移到同地点配对晴图，配套相同假掩膜无云对照。仅为小云合成压力测试，不能推断真实小云性能。分别检查触发率与像素 F1。掩膜由 SCL 提供，不能代替独立人工核查。"""
e.put('protocol.md',protocol.encode());atomic(out/'protocol.md',protocol.encode())
assert weights==(old/'weights.json').read_bytes()
variants='A mask hard single same ungated guardHard area vote mixed primary'.split()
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
 result=[A,M[2::3]>=0,hard,v[2::3]>=0,fuse(h),combined,hard if ok else A,combined if c.mean()>=.05 else A,
         (v>=0).reshape(3,3,264,264).sum(1)>=2,np.where(c,combined,T[2::3]>=0),combined if ok else A]
 return np.stack(result),evidence,raw>=0
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];base=[row['clear'][s] for s in e.K]
 test=json.loads((root/'idea224_adapt01'/(k+'.json')).read_bytes())
 assert e.sha((root/'idea224_adapt01'/(k+'.json')).read_bytes())==json.loads((root/'idea224_adapt01'/(k+'.receipt')).read_bytes())[2]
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
 assert np.array_equal(counts(clear,t),test['clear'])
 assert np.array_equal(obj['full'][2],np.array(test['false'])[3,2::3])
 rec=dict(group=row['group'],clean=test['clear'],box=obj,pairs=[])
 z=np.zeros_like(false);z.ravel()[rng.choice(z.size,676,replace=False)]=True
 rec['scatter']=evaluate(x,seas,z)[0]
 for u,o in zip(sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])),test['pairs'],strict=True):
  i=e.K.index(u['season']);c=np.isin(masks[u['cloud']],[8,9,10])
  assert .1<=c.mean()<=.75 and o['cloud']==u['cloud'] and o['clear']==u['clear'] and i==o['season']
  q=x.copy();q[i]=ims[u['cloud']]
  info,_=evaluate(q,i,c)
  for name,sl in [('full','cloudy'),('inside','covered')]:
   assert np.array_equal(np.array(info[name])[1:4:1][:2],np.array(o[sl])[[0,3],2::3]),(k,name,'control')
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
todo=[s for s in sites if not (out/(s+'.receipt')).exists()]
with cf.ThreadPoolExecutor(3) as reader,cf.ThreadPoolExecutor(2) as writer:
 jobs={};writes=[]
 for j,k in enumerate(todo):
  for s in todo[j:j+4]:
   if s not in jobs:jobs[s]=reader.submit(fetch,s)
  if len(writes)>=3:writes.pop(0).result()
  writes.append(writer.submit(save,k,run(k,jobs.pop(k).result())))
 for w in writes:w.result()
receipts={k:json.loads((out/(k+'.receipt')).read_bytes()) for k in sites}
rr=e.put('counts_receipts.json',js(receipts))
atomic(out/'done.json',js(rr))
print('GPU_DONE',rr,flush=True)
