"""Server share of explicitly assigned train/validation shards; no official test."""
from pathlib import Path
import sys,json,time,concurrent.futures,os,hashlib,traceback
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from local_population_scan import scan,save,ROOT
spec=json.loads((HERE/'worker_assignment.json').read_text())
ROOT.mkdir(parents=True,exist_ok=True)
info=json.loads((HERE/'dataset_info.json').read_bytes())
meta={s['name']:s for s in info['splits'] if s['name'] in ('train','validation')}
expected_sources=json.loads((HERE/'worker_source_hashes.json').read_text())
for name,digest in expected_sources.items():
    if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('Worker source hash mismatch')
completed={};errors=[];started=time.time()
def status(stage,split=None):
    save(ROOT/'worker_status.json',{'stage':stage,'active_split':split,'completed_shards':len(completed),
       'rows_completed':sum(len(v['rows']) for v in completed.values()),'errors':errors,
       'ranges':spec['ranges'],'source_hashes':expected_sources,'elapsed_seconds':time.time()-started,
       'official_test_accessed':False,'P2_allowed':False})
try:
    for split in ('train','validation'):
        jobs=[(split,k,int(meta[split]['shardLengths'][k]),None)
              for lo,hi in spec['ranges'].get(split,[]) for k in range(lo,hi+1)]
        pending=jobs
        for round_no in range(1,5):
            failed=[];errors=[];status('RUNNING',split)
            with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('RUAN_POPULATION_WORKERS','48'))) as pool:
                futures={pool.submit(scan,*j):j for j in pending}
                for f in concurrent.futures.as_completed(futures):
                    job=futures[f]
                    try:completed[(split,job[1])]=f.result()
                    except Exception as exc:
                        failed.append(job);errors.append({'split':split,'shard':job[1],'round':round_no,'error':repr(exc)})
                    status('RUNNING',split)
            if not failed:break
            pending=failed
        if failed:raise RuntimeError('Assigned split incomplete: '+split)
    status('DONE')
except Exception:
    status('FAILED');traceback.print_exc();raise
