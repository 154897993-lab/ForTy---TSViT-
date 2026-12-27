"""Finish integrity aggregation after the live local scan; never release P2."""
from pathlib import Path
import sys,os,json,time,hashlib,shutil,traceback
import psutil
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from population_aggregate import aggregate,write_json
ROOT=Path(os.environ['RUAN_POPULATION_ROOT'])
SOURCE_RUNNER_PID=29792

def progress():
    rows=0;started=0
    for p in (ROOT/'full').glob('*/*_progress.json'):
        try:rows+=json.loads(p.read_text())['rows_done'];started+=1
        except (ValueError,OSError):pass
    done=sum(1 for p in (ROOT/'full').glob('*/*.json') if not p.name.endswith('_progress.json'))
    write_json(ROOT/'live_progress.json',{'stage':'FULL_SCAN_RUNNING','rows_read_including_partial':rows,
        'total_expected':179852,'shards_started':started,'shards_completed':done,
        'updated_unix':time.time(),'local':True,'official_test_accessed':False,
        'formal_freeze_complete':False,'uploaded':False})

try:
    shutil.copy2(HERE/'population_aggregate.py',ROOT/'population_aggregate.py')
    write_json(ROOT/'postprocessor_source.json',{'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'aggregate_sha256':hashlib.sha256((HERE/'population_aggregate.py').read_bytes()).hexdigest(),
        'pid':os.getpid(),'full_scan_source_archive':'local_population_scan.py'})
    while not (ROOT/'full_scan_complete.json').exists():
        progress()
        state=json.loads((ROOT/'workflow_status.json').read_text())
        if state.get('stage')=='INTERRUPTED' or not psutil.pid_exists(SOURCE_RUNNER_PID):
            raise RuntimeError('Scan stopped before all official shards completed; partial work retained')
        time.sleep(15)
    while psutil.pid_exists(SOURCE_RUNNER_PID):time.sleep(5)
    accepted=ROOT/'population_audit/completion.json'
    if not accepted.exists():aggregate(ROOT)
    write_json(ROOT/'workflow_status.json',{'stage':'OFFICIAL_POOL_AUDITED_NUMERIC_GUARDS_PENDING',
        'updated_unix':time.time(),'local':True,'official_test_accessed':False,'uploaded':False,
        'P2_allowed':False,'formal_freeze_complete':False,
        'remaining':['numeric guard lines','final within-split data selection and hashes',
                     'final P2 paired manifests','batch/source confound closure and joint pre3000 protocol'],
        'final_destination':r'G:\第一篇论文\19_本地正式冻结_20261117'})
except Exception as exc:
    write_json(ROOT/'postprocessing_failure.json',{'status':'NOT_COMPLETE','error':str(exc),
        'official_test_accessed':False,'P2_allowed':False})
    traceback.print_exc();raise
