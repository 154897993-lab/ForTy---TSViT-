"""Run from any working directory with Python 3. No network and no GPU."""
import json, csv, hashlib, gzip, sys, subprocess, statistics, re
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def read(f):
 f=R/f
 with (gzip.open if f.suffix=='.gz' else open)(f,'rt',encoding='utf-8-sig',newline='') as h:
  return list(csv.DictReader(h))
def close(x,y,tol=1e-7):
 if abs(float(x)-float(y))>tol:raise AssertionError((x,y))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not __debug__:raise RuntimeError("Use regular Python without -O")
idx=read('receipts/artifact_index.csv')
assert len(idx)==len({i['path']for i in idx})
for r in idx:
 p=R/r['path']
 assert p.resolve().is_relative_to(R) and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],p
 if p.suffix=='.gz':gzip.decompress(p.read_bytes())
receipts=read('receipts/object_hashes.csv')
assert all(re.fullmatch('[a-f0-9]{64}',x['sha256'])for x in receipts)
print('File index and receipt format:',len(idx),'files,',len(receipts),'receipt rows.')
subprocess.run([sys.executable,str(R/'scripts/verify_counts.py')],check=True)
weights=read('data/weight_sha256.csv')
assert {r['model']for r in weights}=={m+str(s)for m in ['A','DualSup','CACstar']for s in [13,14,15]} and len({r['sha256'] for r in weights})==9
meta=json.loads((R/'data/US_inventory.json').read_text())
assert meta['sites']*4==meta['clear']==4180 and sum(meta['paired_by_season'].values())==meta['cloud']==8373
assert meta['clear']+meta['cloud']==meta['observations']==12553 and meta['four_paired_seasons']==560
for exp in ['factorial','fusion']:
 src='us_ablation/'+exp+'/'
 v=defaultdict(dict)
 for r in read(src+'by_seed.csv'):
  k=tuple(r[c] for c in ('cohort','slice','method'))
  tp,fp,fn=map(int,[r['tp'],r['fp'],r['fn']])
  assert min(tp,fp,fn)>=0 and tp+fp+fn<=int(r['pixels'])
  f1=200*tp/(2*tp+fp+fn)
  close(r['F1_pct'],f1)
  assert r['seed'] not in v[k]
  v[k][r['seed']]=f1
 m=read(src+'metrics.csv')
 assert len(m)==len(v)
 for r in m:
  k=tuple(r[c]for c in ('cohort','slice','method'))
  assert set(v[k])=={'13','14','15'}
  f=statistics.mean(v[k].values())
  close(r['forest_F1_pct'],f)
  close(r['vs_A_pp'],f-statistics.mean(v[k[:2]+('A_raw',)].values()))
 print('US',exp,len(m),'means and contrasts independently verified.')
folds=read('data/PASTIS_by_fold.csv')
for x in read('data/table04_pastis_views.csv'):
 rows=[y for y in folds if y['split']==x['split'] and y['method']==x['method']]
 assert len(rows)==5 and {int(y['fold']) for y in rows}==set(range(1,6))
 assert sum(int(y['patches'])for y in rows)==2433
 for col in ['Median','Cloudy','Clearest']:
  if x[col]:
   vals=[float(r[col.lower()])for r in rows]
   close(statistics.mean(vals), x[col])
   close(statistics.stdev(vals),x[col+'_sd'])
print('PASTIS fold splits, means and sample SD verified.')
def macro(mat):
 return statistics.mean(200*mat[j][j]/(sum(mat[j])+sum(row[j]for row in mat)) for j in [1,2,3])
D=Path('forty/val19661')
binmat=json.loads((R/D/'bin_confusions.json').read_text())
bins=read(D/'01_四分箱森林宏F1.csv')
detail=read(D/'03_逐场景分块核验.csv')
assert len(detail)==27 and len(bins)==4
for s in ['13','14','15']:
 name='CACstar'+s
 for mat,row in zip(binmat[name],bins,strict=True):
  close(macro(mat),row['CAC*'+s+' (%)'],.000001)
 cells=defaultdict(lambda:[[0]*9 for _ in range(9)])
 blocks=defaultdict(set)
 for row in read(D/name/'block_confusions.csv.gz'):
  k=(row['scene'],row['cloud_seed'])
  assert row['block_id'] not in blocks[k]
  blocks[k].add(row['block_id'])
  mat=json.loads(row['confusion'])
  assert len(mat)==9 and all(len(a)==9 and min(a)>=0 for a in mat)
  c=cells[k]
  for i,r in enumerate(mat):
   for j,x in enumerate(r):c[i][j]+=x
 assert len(cells)==9
 assert all(sum(m[i][j] for m in binmat[name])==sum(m[i][j] for m in cells.values()) for i in range(9) for j in range(9))
 for row in detail:
  if row['模型']!=name:continue
  k=(row['场景'],row['云种子'])
  assert len(blocks[k])==int(row['空间块数'])==1663
  assert sum(map(sum,cells[k]))==int(row['有效像素'])
  close(macro(cells[k]),row['复算森林宏F1 (%)'])
print('ForTy validation only: 27 scene x model x cloud seed matrices, 12 bin scores verified.')


