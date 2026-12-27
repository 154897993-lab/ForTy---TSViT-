import json,collections
from pathlib import Path
import numpy as np
for archive in ['four_season_pc','four_season_expansion']:
    rows=[json.loads(line) for line in (Path(archive)/'progress.jsonl').read_text().splitlines()]
    winter=[r[2]['winter'] for r in rows if r[1]=='no_winter']
    print(archive,len(winter),'empty',sum(n==0 for n,e in winter),'errors',sum(bool(e) for n,e in winter),'candidate quartiles',np.percentile([n for n,e in winter],[0,25,50,75,100]))
    if archive.endswith('pc'):
        print(collections.Counter(t.split(':')[0] for n,e in winter for t in e))
records={}
for name in ['four_season_expansion/combined','four_season_pc/held_out']:
    path=Path(name)/'zero_v1'
    plan=json.loads((path/'plan.json').read_text())
    names=list(json.loads((path/'weights.json').read_text()))
    print(names)
    for site,r in plan.items():
        assert site not in records
        d=json.loads((path/(site+'.json')).read_text())
        records[site]=(d['group'],len(r['rows']),d['metrics'])
    print('sites',len(records),'blocks',len(set(a[0] for a in records.values())),'pairs',sum(a[1] for a in records.values()))
    for key in ('clear','cloudy','covered','reference'):
        a=np.array([r[2][key] for r in records.values()])
        def f1(v):
            tp,fp,fn,_=np.moveaxis(v,-1,0)
            f=200*tp/(2*tp+fp+fn)
            return np.stack([f[..., [names.index(m+str(s)) for s in [13,14,15]]] for m in ['A','DualSup','CACstar']],axis=-2)
        f=f1(a.sum(0))
        individual=f1(a).mean(-1)
        print(key,'means',f.mean(1).round(3),'delta',(f.mean(1)-f[0].mean()).round(3),'Dual seeds',(f[1]-f[0]).round(2),'wins',sum(individual[:,1]>individual[:,0]),'site mean',round(float((individual[:,1]-individual[:,0]).mean()),3))
