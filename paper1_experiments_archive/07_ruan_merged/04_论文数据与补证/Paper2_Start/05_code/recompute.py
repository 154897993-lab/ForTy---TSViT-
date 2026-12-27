from pathlib import Path
import csv,statistics as st
d=Path(__file__).resolve().parent
r=list(csv.DictReader((d.parent/'02_US/by_seed.csv').open(encoding='utf-8-sig')))
with (d/'recomputed.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f); w.writerow(['地块','范围','方法','种子','森林F1%','参考森林%','预测森林%','占比差pp','精确率%','召回率%','误报占全部%','漏判占全部%','总错分%'])
 for c in ('all_1045','four_paired_seasons_560'):
  for q in ('clear','cloudy','covered'):
   for m in ('A_raw','DualSup_raw','CACstar_raw','DualSup_mask','Fusion_route'):
    x=[]
    for a in r:
     if (a['cohort'],a['slice'],a['method'])!=(c,q,m):continue
     t,p,n,N=[int(a[k]) for k in ['tp','fp','fn','pixels']]
     v=[2*t/(2*t+p+n),(t+n)/N,(t+p)/N,(p-n)/N,t/(t+p),t/(t+n),p/N,n/N,(p+n)/N]
     assert abs(100*v[0]-float(a['F1_pct']))<1e-9
     x.append(v);w.writerow([c,q,m,a['seed']]+[round(100*y,5) for y in v])
    assert len(x)==3
    w.writerow([c,q,m,'三种子平均']+[round(100*st.mean(i),5) for i in zip(*x)])
