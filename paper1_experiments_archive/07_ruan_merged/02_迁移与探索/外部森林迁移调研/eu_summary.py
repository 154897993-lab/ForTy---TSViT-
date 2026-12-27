import numpy as np,collections,csv,json,zipfile
def finish(out,plans,names,put):
 D={x:json.loads((out/(x+'.json')).read_text()) for x in plans}
 rng=np.random.default_rng(13)
 methods=['A','DualSup','CACstar'];ix=np.array([[names.index(m+str(s)) for s in (13,14,15)] for m in methods])
 def ratio(n,d):return np.divide(100.*n,d,out=np.full(n.shape,np.nan),where=d>0)
 def f1(a):
  t,p,n,v=np.moveaxis(a,-1,0)
  return ratio(2*t,2*t+p+n)
 def mat(v):return v[...,ix].mean(-1)
 results=[]
 with open(out/'by_seed.csv','w',newline='') as g,open(out/'regional.csv','w',newline='') as h:
  w=csv.writer(g);w.writerow(['slice','model','tp','fp','fn','pixels','F1','IoU','precision','recall'])
  u=csv.writer(h);u.writerow(['block','A','DualSup','CACstar','DualSup_delta','CACstar_delta'])
  for key in sorted(set(k for d in D.values() for k in d['metrics'])):
   a=collections.defaultdict(lambda:np.zeros((9,4),np.int64));n=0
   for d in D.values():
    if key in d['metrics']:a[d['group']]+=d['metrics'][key];n+=1
   z=np.stack(list(a.values()));v=z.sum(0);t,p,q,_=v.T
   scores=[f1(v),ratio(t,t+p+q),ratio(t,t+p),ratio(t,t+q)]
   typ='type' in key
   for i,name in enumerate(names):w.writerow([key,name,*v[i],*([None]*3+[scores[3][i]] if typ else [s[i] for s in scores])])
   if key=='clear':
    for block,b in zip(a,mat(f1(z))):u.writerow([block,*b,*(b[1:]-b[0])])
   if typ:scores=[scores[-1]]
   main=mat(scores[0]);boot=[]
   if len(a)>=20:
    for j in range(50):
     weights=rng.multinomial(len(a),np.ones(len(a))/len(a),size=100)
     rep=(weights@z.reshape(len(a),-1)).reshape(100,9,4)
     v1=mat(ratio(rep[:,:,0],rep[:,:,0]+rep[:,:,2]) if typ else f1(rep));boot.extend(v1-v1[:,0:1])
   for i,m in enumerate(methods):
    ci=[None,None]
    if boot and np.isfinite(np.array(boot)[:,i]).sum()>=4750:ci=np.nanpercentile(np.array(boot)[:,i],[2.5,97.5])
    results.append([key,n,len(a),m,'recall' if typ else 'F1',main[i],scores[0][ix[i]].std(ddof=1),main[i]-main[0],*ci,*([None]*3 if typ else [mat(b)[i] for b in scores[1:]])])
 with open(out/'results.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['slice','sites','blocks','method','metric','mean_pct','sd_pp','vs_A_pp','low95','high95','IoU','precision','recall']);w.writerows(results)
 with open(out/'retention.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['method','matched_clear_F1','covered_F1','retention_pct'])
  for m in methods:
   v={r[0]:r[5] for r in results if r[3]==m}
   w.writerow([m,v['reference'],v['covered'],100*v['covered']/v['reference'] if v['reference']>0 else None])
 for r in results:
  if r[0] in ['clear','covered','cloudy']:print(r,flush=True)
 (out/'README.txt').write_text("""Frozen ForTy weights. Each included site has four all-clear SCL 4/5/6 dates and is >=4 km from known training/validation centers. Selected dates are 2018 meteorological seasons. Target clear/cloud replacement within 30 days. No fine-tuning. Per-scene STAC offset applied once, no additional shift if earthsearch:boa_offset_applied is true. Clip reflectance to [0,1]. 8-class argmax, classes 0/1 merged. Forest positive F1 (%) pooled per seed then three-seed mean. clear uses each site's fixed four-season reference once. cloudy and covered count all pairs, reference uses exact covered pixels on the paired clear date. Reused observations are not independent. 5000 paired one-degree block bootstrap draws, intervals with >=20 blocks and >=4750 valid draws. Exploratory clear margin -0.5 pp. Cloud bins [10,20), [20,40), [40,60), [60,75]. multiK_J compares J cloudy seasons within sites supporting K season pairs. Type 1/2 recall only. No significance claim if counts are small. Cloud masks and forest labels are automated. See plan and per-site counts for audit.""")
 if out.name=='single_v1':
  doc=out/'README.txt'
  doc.write_text(doc.read_text().replace('four all-clear SCL 4/5/6 dates','at least one all-clear SCL 4/5/6 date').replace("clear uses each site's fixed four-season reference once.","Supplementary single-date comparison only. Use the target seasonal slot, zero other slots after normalization. Each paired clear date counts once per cloud pair.").replace('multiK_J compares J cloudy seasons within sites supporting K season pairs.', 'No four-season inference in this set.'))
 receipt=[]
 for name in ['results.csv','by_seed.csv','retention.csv','regional.csv','README.txt']:receipt.append(put(name,(out/name).read_bytes()))
 (out/'receipts.json').write_text(json.dumps(receipt))
 with zipfile.ZipFile(out/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.suffix in ('.csv','.txt','.json'):z.write(p,p.name)
 print('FINAL',put('results.zip',(out/'results.zip').read_bytes()),flush=True)
