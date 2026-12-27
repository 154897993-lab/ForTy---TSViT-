"""Resume official training metadata only, then audit and upload its package."""
from pathlib import Path
import os, sys, json, time, concurrent.futures, traceback, subprocess

ROOT = Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
CODE = ROOT.parent / 'code'
os.environ['RUAN_POPULATION_ROOT'] = str(ROOT)
sys.path.insert(0, str(CODE))
import local_population_scan as scanner
from population_aggregate import aggregate

def status(stage, **fields):
    scanner.save(ROOT / 'train_only_resume_status.json', dict(stage=stage,
        updated_unix=time.time(), pid=os.getpid(), scope='train_only',
        official_test_accessed=False, P2_allowed=False, **fields))

def main():
    info = json.loads((ROOT / 'dataset_info.json').read_bytes())
    lengths = next(s['shardLengths'] for s in info['splits'] if s['name']=='train')
    assert len(lengths)==1024 and sum(map(int,lengths))==160191
    pending=[]
    for k,n in enumerate(lengths):
        target=ROOT/'full/train'/f'{k:05d}.json'
        if target.exists():
            receipt=json.loads(target.read_text(encoding='utf-8'))
            assert receipt['split']=='train' and len(receipt['rows'])==int(n)
        else:
            checkpoint=target.with_name(target.stem+'_checkpoint.partial')
            if checkpoint.exists():
                try:
                    prior=json.loads(checkpoint.read_text(encoding='utf-8'))
                    assert prior['split']=='train' and prior['expected']==int(n)
                except (ValueError, UnicodeError, AssertionError):
                    backup=checkpoint.with_name(checkpoint.name+'.unreadable_preserved_'+str(time.time_ns()))
                    checkpoint.rename(backup)
            pending.append((k,int(n)))
    for attempt in range(1,5):
        errors=[]
        status('RESUMING_MISSING_TRAIN_SHARDS', pending_shards=len(pending), attempt=attempt)
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
            futures={pool.submit(scanner.scan,'train',k,n,None):(k,n) for k,n in pending}
            for future in concurrent.futures.as_completed(futures):
                k,n=futures[future]
                try: future.result()
                except Exception as exc:
                    errors.append(dict(shard=k,expected=n,error=repr(exc)))
                    traceback.print_exception(type(exc),exc,exc.__traceback__)
                status('RESUMING_MISSING_TRAIN_SHARDS', pending_shards=len(pending),
                    finished_attempt=len(futures)-sum(not f.done() for f in futures), errors=errors, attempt=attempt)
        if not errors: break
        if any(not ('PermissionError' in e['error'] or any(x in e['error'] for x in
            ['Timeout','Connection','HTTPError','SSLError','ReadTimeout'])) for e in errors):
            raise RuntimeError('Non-transient error; inspect train_only_resume_status.json')
        pending=[(e['shard'],e['expected']) for e in errors]
    if errors:
        scanner.save(ROOT/'train_only_remaining_errors.json',errors)
        raise RuntimeError('Training shards still incomplete; checkpoints preserved')
    status('TRAIN_ONLY_AGGREGATING')
    receipt=aggregate(ROOT,split_only='train')
    assert receipt['samples']==160191
    status('TRAIN_ONLY_STATISTICS_READY',samples=160191)
    uploader=Path(__file__).parent/'upload_verified_training_statistics.py'
    result=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(uploader)])
    status('TRAIN_STATISTICS_READY_UPLOAD_FINISHED',samples=160191,upload_exit_code=result.returncode)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        status('INTERRUPTED',error=repr(exc));traceback.print_exc();raise
