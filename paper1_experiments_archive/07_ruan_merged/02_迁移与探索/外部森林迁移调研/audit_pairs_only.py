import json, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
p=Path('formal_manifest.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808'
m=json.loads(p.read_bytes())
for split in ['train','valid']:
    pairs=[r for r in m['pairs'] if r['partition']==split]
    stats=Counter()
    for roi in sorted(set(r['roi'] for r in pairs)):
        with np.load('formal_data/development/'+roi+'.npz') as z:
            y,x,c,s,d=[z[k] for k in ('labels','x','cloud','snow','dates')]
            d=list(d.astype(str))
            assert len(set(d))==len(d) and x.shape==(len(d),10,*y.shape) and c.shape==s.shape==(len(d),*y.shape)
            assert set(np.unique(y[y>=0]))<={0,1}
            valid=(y>=0)&(c<=100)&(s<20)&(x!=0).any(1)
            clear=valid&(c<60)
            for r in pairs:
                if r['roi']!=roi: continue
                a,b=d.index(r['clear']),d.index(r['cloud'])
                ok=clear[a]&valid[b]
                mask=ok&(c[b]>=60)
                stats.update(dict(pairs=1,valid=int(ok.sum()),cloud=int(mask.sum()),forest=int((ok&(y==1)).sum()),cloud_forest=int((mask&(y==1)).sum()),empty=int(not ok.any()),no_cloud_forest=int(not (mask&(y==1)).any()),both=int((mask&(y==1)).any() and (mask&(y==0)).any()),extra=int(len(d)>2),previous=int(any(t<r['cloud'] and t!=r['clear'] for t in d)),clean0=int(not (valid[a]&~clear[a]).any()),mixed=int(((c[b]>0)&(c[b]<100)&ok).any())))
    print(split,dict(stats),flush=True)
