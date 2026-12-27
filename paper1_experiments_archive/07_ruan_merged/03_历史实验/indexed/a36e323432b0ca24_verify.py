from pathlib import Path
import csv,json,hashlib,statistics as st,zipfile
import numpy as np
root=Path(__file__).resolve().parent
base=root/'cacstar_s1s3_blocks'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def rows(f):
 with f.open(encoding='utf-8-sig',newline='') as h:yield from csv.DictReader(h)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def f1(mat):
 a=mat.copy()
 a[0]=0
 assert min(a.sum(1)[1:4])>0
 return float(np.mean([2*int(a[j,j])/(int(a[j].sum())+int(a[:,j].sum())) for j in (1,2,3)]))
def check(x,y):assert abs(float(x)-float(y))<1e-10,(x,y)
def table(name,header,values):
 with (root/name).open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.writer(h);w.writerow(header);w.writerows(values)
bins=['M <= 0.1','0.1 < M <= 0.5','0.5 < M <= 0.9','M > 0.9']
ref=read(root/'reference.json')
counts=read(root/'bin_confusions.json')
summary=read(base/'summary.json')
verify={};vals=[];sc=[];common=None;detail=[]
for seed in (13,14,15):
 n='CACstar'+str(seed)
 d=base/'eval'/n
 meta=read(d/'eval_summary_S1S3.json')
 b=read(d/'cloud_mask_binned_metrics.json')
 for j in (meta,b):
  assert j['split']=='validation' and j['test_20148_accessed'] is False and j['official_test_accessed'] is False
  assert j['checkpoint_sha256']==ref['weights'][n] and str(j['train_seed']).endswith(str(seed))
 assert meta['samples']==19661 and meta['scenes']==['S1','S2','S3']
 assert len(set(meta['eval_cloud_seeds']))==3
 expected={(s,str(c)) for s in meta['scenes'] for c in meta['eval_cloud_seeds']}
 mm={k:np.zeros((9,9),dtype=np.int64) for k in expected}
 ids={k:set() for k in expected}
 f=d/'block_confusions.csv'
 for r in rows(f):
  key=(r['scene'],r['cloud_seed'])
  bid=r['block_id'];assert bid and bid not in ids[key];ids[key].add(bid)
  m=np.array(json.loads(r['confusion']))
  assert m.shape==(9,9) and m.dtype.kind in 'iu' and m.min()>=0
  mm[key]+=m
 for k in expected:
  if common is None:common=ids[k]
  assert len(ids[k])==1663 and ids[k]==common
 metrics=list(rows(d/'metrics_by_scene.csv'))
 assert len(metrics)==9 and {(r['scene'],r['cloud_seed']) for r in metrics}==expected
 for r in metrics:
  k=r['scene'],r['cloud_seed'];m=mm[k]
  assert m.sum()==int(r['valid_pixels'])
  check(f1(m),r['forest_macro_f1'])
  detail.append([n,*k,1663,int(m.sum()),f1(m)*100])
 v=[st.mean(f1(m) for (s,c),m in mm.items() if s==scene) for scene in meta['scenes']]
 v.append(st.mean(v))
 for k,x in zip(['S1','S2','S3','F_cloud'],v):check(x,meta['headline'][k])
 sc.append(v)
 cm=np.array(counts[n])
 assert cm.shape==(4,9,9) and cm.min()>=0 and np.array_equal(cm.sum(0),sum(mm.values()))
 v=[]
 for label,m in zip(bins,cm):
  x=f1(m);v.append(x)
  check(x,b['bins'][label]['forest_macro_f1']);check(x,summary['models'][n]['bins_forest_macro_f1'][label])
  assert int(m[1:].sum())==b['bins'][label]['n_pixels']==ref['pixels'][label]
 vals.append(v)
 verify[n]=dict(block_rows=sum(map(len,ids.values())),scenes=len(expected),blocks_per_scene=1663,sha256=sha(f),matches_previous_sha256=sha(f)==ref['hashes'][n],max_delta_vs_previous_pp=max(abs(100*x-ref['previous_pct'][n][k]) for k,x in zip(bins,v)))
def export(file,labels,data):
 out=[]
 for key,z in zip(labels,zip(*data)):
  out.append([key,*[round(100*x,6) for x in [*z,st.mean(z),st.stdev(z)]]])
 table(file,['分组','CAC*13 (%)','CAC*14 (%)','CAC*15 (%)','均值 (%)','样本标准差 (pp)'],out)
 print(out)
export('01_四分箱森林宏F1.csv',bins,vals)
export('02_场景森林宏F1.csv',['S1','S2','S3','F_cloud'],sc)
table('03_逐场景分块核验.csv',['模型','场景','云种子','空间块数','有效像素','复算森林宏F1 (%)'],detail)
print(verify)
(root/'audit.json').write_text(json.dumps(verify,indent=2))
