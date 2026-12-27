"""Upload the verified training-only statistics once ready; no training/test launch."""
from pathlib import Path
import sys,json,time,hashlib,zipfile,psutil,traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,upload
ROOT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_population_20261117_v1'

def status(stage,**extra):
    value={'stage':stage,'updated_unix':time.time(),'local_root':str(ROOT),'server_directory':REMOTE,
      'official_test_accessed':False,'P2_allowed':False,**extra}
    target=ROOT/'training_statistics_upload_status.json';temporary=target.with_suffix('.part')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(target)

try:
    status('WAITING_VERIFIED_TRAINING_STATISTICS')
    while not (ROOT/'train_delivery_ready.json').exists():
        if not ROOT.exists():raise RuntimeError('G drive unavailable; verified archive not yet available')
        state=json.loads((ROOT/'workflow_status.json').read_text())
        if state.get('stage')=='INTERRUPTED':raise RuntimeError('Statistics interrupted; do not upload incomplete files')
        child=json.loads((ROOT/'child_process.json').read_text())
        if not psutil.pid_exists(child['pid']):raise RuntimeError('Scanner no longer running; verified training archive not published')
        time.sleep(15)
    receipt=json.loads((ROOT/'train_delivery_ready.json').read_text(encoding='utf-8'))
    if receipt['samples']!=160191 or receipt['candidate_rows_verified']!=3000 or receipt['official_test_accessed'] is not False:
        raise ValueError('Training receipt scope mismatch')
    archive=Path(receipt['archive']).resolve(strict=True)
    if not archive.is_relative_to(ROOT.resolve()):raise ValueError('Archive outside current run')
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=receipt['sha256']:raise ValueError('Local archive SHA mismatch')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Local ZIP CRC failure')
        checks=json.loads(z.read('train_population_audit/SHA256SUMS.json'))
        for rel,expected in checks.items():
            if hashlib.sha256(z.read('train_population_audit/'+rel)).hexdigest()!=expected:raise ValueError('Internal manifest mismatch')
    prep="""from pathlib import Path
import json,hashlib
p=Path(REMOTE)
if not p.parent.is_dir():raise RuntimeError('Expected shared project not available')
p.mkdir(exist_ok=True)
existing=p/'train_population_statistics_VERIFIED.zip'
if existing.exists() and hashlib.sha256(existing.read_bytes()).hexdigest()!=EXPECTED:raise RuntimeError('Existing server delivery differs; preserve it')
print(json.dumps({'already_uploaded':existing.exists()}))
""".replace('REMOTE',repr(REMOTE)).replace('EXPECTED',repr(digest))
    last_error=None
    for attempt in range(1,4):
        try:
            status('UPLOADING_VERIFIED_TRAINING_STATISTICS',attempt=attempt,archive_sha256=digest,bytes=archive.stat().st_size)
            response=run('/root/miniconda3/bin/python -',prep.encode('utf-8'))
            exists=json.loads(response.stdout)['already_uploaded']
            if not exists:upload(archive,REMOTE+'/train_population_statistics_VERIFIED.zip.incoming')
            verify="""from pathlib import Path
import hashlib,json,zipfile,time
p=Path(REMOTE);dest=p/'train_population_statistics_VERIFIED.zip';incoming=p/'train_population_statistics_VERIFIED.zip.incoming'
source=dest if dest.exists() else incoming
if hashlib.sha256(source.read_bytes()).hexdigest()!=EXPECTED:raise ValueError('Server archive SHA mismatch')
with zipfile.ZipFile(source) as z:
 if z.testzip() is not None:raise ValueError('Server ZIP CRC failed')
 for name in z.namelist():
  rel=Path(name)
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Archive path escapes delivery')
 if not (p/'train_population_audit').exists():z.extractall(p)
 checks=json.loads(z.read('train_population_audit/SHA256SUMS.json'))
 for rel,expected in checks.items():
  if hashlib.sha256((p/'train_population_audit'/rel).read_bytes()).hexdigest()!=expected:raise ValueError('Extracted server file mismatch')
if source==incoming:incoming.replace(dest)
receipt={'status':'VERIFIED_TRAINING_STATISTICS_UPLOADED','archive_sha256':EXPECTED,'samples':160191,'server_directory':str(p),'official_test_accessed':False,'P2_allowed':False,'timestamp_unix':time.time()}
(p/'upload_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
""".replace('REMOTE',repr(REMOTE)).replace('EXPECTED',repr(digest))
            result=run('/root/miniconda3/bin/python -',verify.encode('utf-8'))
            status('VERIFIED_TRAINING_STATISTICS_UPLOADED',server_receipt=json.loads(result.stdout))
            break
        except Exception as exc:
            last_error=repr(exc)
            status('UPLOAD_RETRY_PENDING',attempt=attempt,error=last_error)
            if attempt==3:raise
            time.sleep(30)
except Exception as exc:
    try:status('NOT_UPLOADED',error=repr(exc))
    except OSError:pass
    traceback.print_exc();raise
