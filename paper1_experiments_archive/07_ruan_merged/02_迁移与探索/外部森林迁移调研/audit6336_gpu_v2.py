import eu_eval as e
import numpy as np,json,io,csv,zipfile,itertools,sys
from pathlib import Path
root=e.root
site='0006336'
out=root/'audit6336'
out.mkdir(exist_ok=True)
plan=json.loads((root/'four_season_pc/plan.json').read_bytes())[site]
weights=json.loads((root/'zero_v1/weights.json').read_bytes())
for name,meta in weights.items():
    assert e.sha(Path(meta[0]).read_bytes())==meta[1] and not e.E.M[name].training
print('GPU',e.E.torch.cuda.get_device_name(),flush=True)
offset=e.offset
e.offset=lambda url:plan['pc_offsets'][url] if url in plan['pc_offsets'] else offset(url)
ims,scl,y,offs=e.load(plan)
dates=[plan['clear'][k] for k in e.K]
base=np.stack([ims[d] for d in dates])
truth=y>0
count=json.loads((root/'four_season_pc/held_out/zero_v1/0006336.json').read_bytes())['metrics']['clear']
bands='B02 B03 B04 B05 B06 B07 B08 B8A B11 B12'.split()
methods=['A','DualSup','CACstar']
idx=[[e.names.index(m+str(s)) for s in (13,14,15)] for m in methods]
raw=[]
stats=[]
experiments={'base':base}
for i,day in enumerate(dates):
    data=e.s3.get_object(Bucket=e.B,Key=e.P+plan['inputs'][day][0])['Body'].read()
    a=np.load(io.BytesIO(data))
    dn=a['dn'].astype(float)-offs[day]
    raw.append(dn)
    print(e.K[i],day,offs[day],np.unique(scl[day],return_counts=True),np.round(dn.mean((1,2))),flush=True)
    for j,b in enumerate(bands):
        v=dn[j]
        stats.append([day,b,*np.percentile(v,[0,1,50,99,100]),v[truth].mean(),v[~truth].mean(),base[i,j].mean(),base[i,j].std()])
        x=base.copy()
        x[i,j]=0
        experiments['mute_'+e.K[i]+'_'+b]=x
    x=base.copy()
    x[i]=0
    experiments['mute_'+e.K[i]]=x
for j,b in enumerate(bands):
    x=base.copy()
    x[:,j]=0
    experiments['mute_all_'+b]=x
for i,j in itertools.combinations(range(4),2):
    x=base.copy()
    x[[i,j]]=0
    experiments['mute_'+e.K[i]+'_'+e.K[j]]=x
comparisons=[]
allssl=base.copy()
ssl=set()
allpc=base.copy()
pc=set()
for path in sorted(out.glob('*.npz')):
    a=np.load(path)
    i=dates.index(str(a['day']))
    url=str(a['url'])
    shift=int(a['shift']) if int(a['shift'])>=0 else offset(url)
    dn=a['dn'].astype(float)-shift
    difference=dn-raw[i]
    print('MATCH',path.name,'mean_abs_diff',round(abs(difference).mean(),3),'SCL_agree',round((scl[dates[i]]==a['scl']).mean(),4) if 'scl' in a else None,'is_original',url==plan['inputs'][dates[i]][2],flush=True)
    for j,b in enumerate(bands):
        comparisons.append([path.name,b,difference[j].mean(),np.abs(difference[j]).mean(),np.corrcoef(dn[j].ravel(),raw[i][j].ravel())[0,1]])
    if a['dn'].min()<=0:continue
    x=base.copy()
    x[i]=e.E.norm(dn,i)
    if '_SSL_' in path.name:
        allssl[i]=x[i]
        ssl.add(i)
    if '_PC_' in path.name:
        allpc[i]=x[i]
        pc.add(i)
    if url!=plan['inputs'][dates[i]][2]:
        experiments['swap_'+path.stem]=x
        for j,b in enumerate(bands):
            z=base.copy()
            z[i,j]=x[i,j]
            experiments['swap_'+path.stem+'_'+b]=z
if len(pc)==4:experiments['all_PC']=allpc
assert len(ssl)==4
experiments['all_SSL']=allssl
results={}
for name,x in experiments.items():
    pred=e.E.predict(e.E.pad(x.reshape(40,264,264))[None])[:,0,:264,:264]
    tp=(pred&truth).sum((1,2))
    fp=pred.sum((1,2))-tp
    fn=truth.sum()-tp
    if name=='base':
        check=np.stack([tp,fp,fn],1)
        print('REPRO_COUNT_MAX_DIFF',np.max(np.abs(check-np.array(count)[:,:3])),flush=True)
    scores=200*tp/(2*tp+fp+fn)
    results[name]=[scores[idx].mean(1).tolist(),scores.tolist(),(100*tp/truth.sum()).tolist(),[float(100*t/n) if n else None for t,n in zip(tp,tp+fp)]]
    if name=='base' or len(name.split('_'))==2 or name.startswith('swap_') and len(name.split('_'))==4:
        print(name,np.round(results[name][0],3),flush=True)
for key in ('mute_winter_','mute_spring_','mute_summer_','mute_fall_','mute_all_'):
    values=[(name,round(v[0][1]-results['base'][0][1],3)) for name,v in results.items() if name.startswith(key) and name.split('_')[-1] in bands]
    print(key,sorted(values,key=lambda a:-abs(a[1]))[:4])
with (out/'scores.json').open('w') as f:json.dump(dict(order=e.names,methods=methods,columns=['mean_f1','seed_f1','seed_recall','seed_precision'],results=results),f,allow_nan=False)
for name,header,rows in [('spectra','date band min p01 p50 p99 max forest_mean other_mean zmean zsd',stats),('comparison','file band bias mae corr',comparisons)]:
    with (out/(name+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
archive=out/'diagnostic_v2.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for filename in ['ssl.json','spectra.csv','scores.json','comparison.csv']:z.write(out/filename,filename)
    for p in [root/'audit6336_gpu_v2.py',root/'ssl6336.py',root/'audit6336_sources.py.ready',root/'zero_v1/weights.json',root/'four_season_pc/plan.json']:z.write(p,p.name)
e.out=out
rec=e.put('diagnostic_v2.zip',archive.read_bytes())
print('S3',rec,e.put('diagnostic_v2.receipt.json',json.dumps(rec).encode()))
for name in ['base','all_SSL']:
 print(name,np.round(results[name][1:],2))
print('corr',sorted((r[-1],r[0],r[1]) for r in comparisons if 'SSL' in r[0])[:5])
