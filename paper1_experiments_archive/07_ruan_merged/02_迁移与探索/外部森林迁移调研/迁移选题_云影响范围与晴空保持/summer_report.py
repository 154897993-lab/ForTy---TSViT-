import boto3,io,zipfile,json,csv,hashlib,numpy as np
s=boto3.client('s3',region_name='us-west-2')
b='paper1-forty-20261125-7a4c'
prefix='external-forest/ssl4eo-eu-forest-2018-v1/'
sha=lambda x:hashlib.sha256(x).hexdigest()
def get(k):
 r=s.get_object(Bucket=b,Key=k);buf=r['Body'].read();assert sha(buf)==r['Metadata']['sha256']
 return buf
def read(folder):
 root=prefix+folder+'/'
 k,n,h,etag,rid=json.loads(get(root+'summer_receipt.json'))
 buf=get(k);assert sha(buf)==h and len(buf)==n
 z=zipfile.ZipFile(io.BytesIO(buf));assert z.testzip() is None
 a=json.loads(z.read('counts.json'));mm={}
 for tag in ['dev_ready','case_ready']:mm.update(json.loads(z.read(tag+'.json'))['receipts'])
 assert set(mm)==set(a) and len(a)==225 and all(sha(json.dumps(a[k],sort_keys=True).encode())==mm[k][2] for k in a)
 print(folder,'VERIFIED',rid)
 return a,z
def score(x):
 tp,fp,fn,n=np.moveaxis(np.array(x),-1,0)
 with np.errstate(invalid='ignore',divide='ignore'):
  return (200*tp/(2*tp+fp+fn)).mean(-1)
def summer(a):
 return [r for k in a if k!='0034392' for r in a[k]['events'] if 6<=int(r['day'][5:7])<=8]

def path8():
 root=prefix+'idea224_diag08/'
 k,n,h,_,rid=json.loads(get(root+'receipt.json'))
 buf=get(k);assert sha(buf)==h and len(buf)==n
 z=zipfile.ZipFile(io.BytesIO(buf));assert z.testzip() is None
 print('PATH VERIFIED',rid)
 rows=list(csv.DictReader(io.StringIO(z.read('path.csv').decode())))
 for r in rows:
  if r['steps']=='64' and (r['region']=='lost' or r['model']=='F'):
   print(r['region'],r['model'],r['events'],'res',round(float(r['residual']),5),[(v,round(float(r[v]),3)) for v in r if v.startswith('B')])
 return rows

from pathlib import Path
import time
while not all('\nVERIFIED [' in Path(n+'.log').read_text() for n in ['diag07','diag08','diag09']):
 for n in ['diag07','diag08']:
  if 'Traceback' in Path(n+'.log').read_text().split('FROZEN')[-1]:raise RuntimeError(n)
 time.sleep(8)
rows=path8()
a,z=read('idea224_diag06')
y,u=read('idea224_diag07')
assert z.read('weights.json')==u.read('weights.json')==get(prefix+'idea224_mask/weights.json')
k0='0034392'
multi=[(a,z),(y,u)]
names=[]
for data,arc in multi:
 table=list(csv.DictReader(io.StringIO(arc.read('scores.csv').decode())))
 names.append([r['input'] for r in table if r['scope']=='dev'])
 assert len(names[-1])==len(set(names[-1]))
 for scope,vals in [('dev',[v for k in data if k!=k0 for v in data[k]['events']])]+[(v['day'],[v]) for v in data[k0]['events']]+([('summer',summer(data))] if data is y else []):
  ans=score(np.array([v['count'] for v in vals]).sum(0))
  target=np.array([[float(r[t]) for t in ('D','A','C','2D+A','2D+C','2D+A+C')] for r in table if r['scope']==scope])
  assert np.allclose(ans,target,rtol=0.,atol=1e-8)
def make(k):
 assert a[k]['group']==y[k]['group']
 pairs=[]
 for aa,bb in zip(a[k]['events'],y[k]['events'],strict=True):
  assert aa['day']==bb['day'] and aa['count'][:2]==bb['count'][:2]
  if 6<=int(aa['day'][5:7])<=8:
   pairs.append(aa['count'][:2]+aa['count'][2::2]+bb['count'][2:])
 return np.asarray(pairs)
allsets={k:make(k) for k in a}
modes=names[0][:2]+names[0][2::2]+names[1][2:]
print('modes',modes)
old={k:v for k,v in allsets.items() if len(v)>0 and k!=k0}
blocks=sorted({a[k]['group'] for k in old})
print('summer only',len(old),sum(map(len,old.values())),len(blocks))
assert len(old)==190 and sum(map(len,old.values()))==404
case=allsets[k0][0]
ix=[0,1,2,5]
cc=score(case);pc=np.array([v.sum(0) for v in old.values()])
pooled=score(pc.sum(0));sites=score(pc)
B=len(blocks)
w=np.random.default_rng(13).multinomial(B,[1/B]*B,size=5000)
X=np.zeros((B,len(modes),2,3,4))
for k,v in old.items():X[blocks.index(a[k]['group'])]+=v.sum(0)[:,[0,5]]
def boot(j):return score((w @ X[:,j].reshape(B,-1)).reshape(len(w),2,3,4))
ref=boot(0)
f=io.StringIO()
writer=csv.writer(f)
writer.writerow(['mode','aug_D','aug_A','aug_C','aug_fused','aug_gain_vs_D','aug_change_vs_clean','summer_D','summer_A','summer_C','summer_fused','summer_gain_vs_D','summer_change_vs_clean','lower95','upper95','worse_sites','median_site_change'])
for j,label in enumerate(modes):
 diff=sites[:,j,5]-sites[:,0,5]
 ci=np.percentile(boot(j)[:,1]-ref[:,1],[2.5,97.5])
 writer.writerow([label,*cc[j,ix],cc[j,5]-cc[j,0],cc[j,5]-cc[0,5],*pooled[j,ix],pooled[j,5]-pooled[j,0],pooled[j,5]-pooled[0,5],*ci,(diff<0).sum(),np.median(diff)])
 if label.split('_')[-1] in ['summer','clear','B05','B07','B03','B04','rededge','all']:
  print(label,cc[j,ix].round(2),pooled[j,ix].round(2),'CI',ci.round(2),int((diff<0).sum()))
for mode in ('drop','local','time','half'):
 for title,arr in [('case',cc),('dev',pooled)]:
  r=sorted([(float(arr[j,5]-arr[0,5]),name) for j,name in enumerate(modes) if name.startswith(mode+'_B')])
  print(title,mode,[(q,round(y,2)) for y,q in r[:4]])

pack=io.BytesIO()
root=prefix+'idea224_diag09/'
def bundle(src,folder,rec):
 receipt=get(prefix+folder+'/'+rec);k,n,h,et,rid=json.loads(receipt)
 blob=get(k);assert len(blob)==n and sha(blob)==h
 z=zipfile.ZipFile(io.BytesIO(blob))
 assert z.testzip() is None and z.read('weights.json')==get(prefix+'idea224_mask/weights.json')
 src.writestr(folder+'/receipt.json',receipt)
 src.writestr(folder+'/'+k.split('/')[-1],blob)
 return z
with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as src:
 for folder in ('idea224_diag06','idea224_diag07'):bundle(src,folder,'summer_receipt.json')
 z8=bundle(src,'idea224_diag08','receipt.json');src.writestr('path.csv',z8.read('path.csv'))
 z9=bundle(src,'idea224_diag09','receipt.json');src.writestr('pair.csv',z9.read('pair.csv'))
 src.writestr('summer_comparison.csv',f.getvalue().encode('utf-8-sig'))
 src.write(Path(__file__),'summer_report.py')
 src.writestr('README.txt',f"""夏季波段敏感性诊断 | 0034392 与原开发集分开报告
基于原 A、CAC*、DualSup 各 3 份权重，无训练。Aug 是 0034392 的 8 月 11 日云像素位置，晴图取 8 月 6 日。summer 是开发集 224 个地块中实际具有夏季云观测的 190 个地块、404 个日期地块对，{B} 个一度地理块。以晴空四季输入替换夏季信息，只在对应云掩膜区域计分。每种子先汇总计数算正类森林 F1，后平均。均为受控诊断，不能当作真实部署时能得到晴图。多个日期可复用同一地块。变化按百分点计算，置信区间为配对重抽地理块 5000 次，未做多重比较校正。
summer_comparison.csv 中 clear 保留四季，no_summer 将整季置为训练均值。drop 将指定波段替换为训练均值，local 替换为本地块均值，time 为同位置春秋反射率平均，half 为向训练均值靠拢一半。all 指全部夏季波段。C 为 CAC*，D 为 DualSup。worse_sites 比较融合模型与其完整晴空输入。
pair.csv 为新增地块的联合替换，zero 与 drop 一致。still_missed 是整季缺失时 DualSup 正确而融合漏判的森林像素种子对，在指定输入下仍被融合漏判的次数。
path.csv 是从夏季缺失到完整恢复的插值诊断，数值表示对判别分数变化的贡献，不能换算为 F1 百分点。不同波段影响可相互抵消。lost 为上述 4460 次，forest 为该云掩膜下全部真实森林像素种子对。每个文件夹内含原始结果和回执。""".encode('utf-8-sig'))
assert zipfile.ZipFile(pack).testzip() is None
def put(key,blob):
 k=root+key
 r=s.put_object(Bucket=b,Key=k,Body=blob,Metadata={'sha256':sha(blob)})
 assert get(k)==blob
 return [k,len(blob),sha(blob),r['ETag'],r['ResponseMetadata']['RequestId']]
rr=put('summer_report.zip',pack.getvalue())
put('summer_report_receipt.json',json.dumps(rr).encode())
print('FINAL VERIFIED',rr,flush=True)
