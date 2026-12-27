"""Read-only frozen inference, isolated results, run in EU18."""
import os,time,json,io,fcntl,traceback,collections,concurrent.futures as cf
from pathlib import Path
import numpy as np
root=Path.home()/'eu18';os.chdir(root)
out=root/'idea224_adapt01';out.mkdir(exist_ok=True)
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
for name,buf in [('plan.json',plan),('weights.json',weights),('adapt224.py',Path(__file__).read_bytes()),('eu_eval.py',(root/'eu_eval.py').read_bytes()),('six_eval.py',Path('six_eval.py').read_bytes())]:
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


protocol="""# 固定四季观测的自适应选择实验

本轮先固定规则再做前向推理。延续已分析过的 224 个地块，814 对真实晴云观测，112 个空间块，九份冻结权重，无外部训练。探索性验证。同一地块和日期配对、三个种子各自计算。未读取 ForTy 封存测试集。

主候选用 DualSup 的同一个种子。整图无云时使用同种子的 A，另报不切换时原模型的晴空结果。有云时 M 为只将当季 SCL 8/9/10 替换为该季训练均值的预测，D 为屏蔽当季的预测。云外沿用 M。云内若 21×21 像素邻域至少一半为云，且将 D 的剩余三季各单独移除一次后至少两次仍支持 D 的森林二分类，则选 D，否则选 M。所有规则只读输入与模型输出。配对晴空日期和标签不参与选择。

对照包括统一掩膜 M、整季屏蔽 D、整图按 50% 云量选 D 或 M、云内全部用 D、单独使用局部密度或季节稳定性、云内对 M 和 D 的分类间隔取均值、按局部云量连续衰减当季可见输入。三种权重均跑相同规则。主判据为 DualSup 主候选在有云全图、云区同时超过 DualSup 的 M，空间块配对重采样 5000 次，种子 13。对比最简单的云内 D 云外 M，判断复杂选择是否值得。报告逐种子、各档云量与云外分数。其他规则探索性报告，不根据分数改写主候选。

晴空同时和 A、DualSup 比。对严格晴空无云时沿用 A 属于规则保证。每地块另用固定随机种子在一季晴空图内虚报一个 26×26 像素云块（约 0.97%），评估误触发后全图相对 A 的损失。预设晴空非劣界为 −0.5 个百分点。压力测试不能替代真实云检误差样本。云区评测沿用同一 SCL，为内部对照。
"""
e.put('protocol.md',protocol.encode());atomic(out/'protocol.md',protocol.encode())
assert weights==(old/'weights.json').read_bytes()
methods=['A','CACstar','DualSup']
variants=['mask','drop','scene','hard','density','support','adaptive','blend','attenuate']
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
def choose(x,i,c):
 d=density(c)
 a=np.repeat(x[None],4,axis=0)
 a[1,i,:,c]=0;a[2,i]=0
 a[3]=a[1];a[3,i]*=(1-d)[None]
 raw,mm,dd,atten=margins(a)
 b=np.repeat(a[2:3],3,axis=0)
 for j,h in enumerate(t for t in range(4) if t!=i):b[j,h]=0
 reduced=margins(b)
 M=mm>=0;D=dd>=0
 stable=((reduced>=0)==D[None]).sum(0)>=2
 dense=c&(d>=.5)
 return [M,D,D if c.mean()>=.5 else M,np.where(c,D,M),np.where(dense,D,M),np.where(c&stable,D,M),
         np.where(dense&stable,D,M),np.where(c,mm+dd>=0,M),atten>=0],raw>=0
def counts(z,t,mask=None):
 if mask is not None:z=z[...,mask];t=t[mask]
 else:z=z.reshape(*z.shape[:-2],-1);t=t.ravel()
 tp=(z&t).sum(-1)
 return np.stack([tp,z.sum(-1)-tp,t.sum()-tp,np.full_like(tp,t.size)],-1)
def run(k,stuff):
 ims,masks,y,_=stuff
 row=sites[k];base=[row['clear'][s] for s in e.K]
 orig=json.loads((old/(k+'.json')).read_bytes())
 assert e.sha((old/(k+'.json')).read_bytes())==json.loads((old/(k+'.receipt')).read_bytes())[2]
 t=y>0
 x=np.stack([ims[d] for d in base])
 assert all(np.isin(masks[d],[4,5,6]).all() for d in base)
 rng=np.random.default_rng(13000+int(k))
 r,j=rng.integers(0,239,2);seas=int(rng.integers(4))
 false=np.zeros((264,264),bool);false[r:r+26,j:j+26]=True
 stress,clear=choose(x,seas,false)
 records=dict(group=row['group'],clear=counts(clear,t).tolist(),false=counts(np.stack(stress),t).tolist(),pairs=[])
 for u,oldrec in zip(sorted(row['rows'],key=lambda v:(int(v['gap']),v['cloud'])),orig,strict=True):
  i=e.K.index(u['season']);c=np.isin(masks[u['cloud']],[8,9,10])
  assert .1<=c.mean()<=.75 and oldrec['cloud']==u['cloud'] and oldrec['clear']==u['clear'] and i==oldrec['season']
  q=x.copy();q[i]=ims[u['cloud']]
  pred,raw=choose(q,i,c)
  z=np.stack(pred)
  rec=dict(season=i,cloud=u['cloud'],clear=u['clear'],frac=float(c.mean()))
  for region,v in [('cloudy',None),('covered',c)]:
   m=counts(z,t,v)
   audit=np.stack([counts(raw,t,v),m[0],m[1]],axis=1)
   assert np.array_equal(audit,np.array(oldrec[region])[:,:3]),(k,region,'control mismatch',np.max(abs(audit-np.array(oldrec[region])[:,:3])))
   rec[region]=m.tolist()
  records['pairs'].append(rec)
 return js(records)
def save(k,buf):
 for a in range(3):
  try:
   rr=e.put('counts/'+k+'.json',buf)
   assert e.sha(e.s3.get_object(Bucket=e.B,Key=rr[0])['Body'].read())==rr[2]
   atomic(out/(k+'.json'),buf);atomic(out/(k+'.receipt'),js(rr))
   print('ADAPT',k,len(sites[k]['rows']),time.strftime('%H:%M:%S'),flush=True)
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
