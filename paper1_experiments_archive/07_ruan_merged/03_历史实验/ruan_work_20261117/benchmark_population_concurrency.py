"""Matched read-only concurrency check against previously completed metadata."""
from pathlib import Path
import sys,json,time,concurrent.futures,hashlib
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from local_population_scan import Remote,record,BASE
ROOT=HERE/'local_freeze_staging_20261117'
paths=[p for p in sorted((ROOT/'full/train').glob('*.json')) if not p.name.endswith('_progress.json')][:48]
refs=[json.loads(p.read_text())['rows'][0] for p in paths]

class Bounded(Remote):
    def __init__(self,url):
        super().__init__(url)
        original=self.session.get
        self.session.get=lambda *args,**kwargs:original(*args,**{**kwargs,'timeout':(4,8)})

def one(ref):
    r=Bounded(BASE+ref['shard'])
    row,_=record(r,int(ref['byte_offset']),ref['split'],ref['shard'],ref['index_in_shard'])
    if row!=ref:raise ValueError('Metadata differs from previously verified source')
    return {'requests':r.requests,'bytes':r.bytes}

results=[]
for workers in [24,48]:
    t=time.perf_counter();ok=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,r) for r in refs]
        for f in concurrent.futures.as_completed(futures):
            try:ok.append(f.result())
            except Exception as exc:errors.append(repr(exc))
    duration=time.perf_counter()-t
    result={'workers':workers,'samples':len(refs),'passed':len(ok),'errors':errors,
      'seconds':duration,'samples_per_second':len(ok)/duration,'all_metadata_exact':len(ok)==len(refs),'official_test_accessed':False}
    results.append(result);print(json.dumps(result),flush=True)
(ROOT/'concurrency_benchmark.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
