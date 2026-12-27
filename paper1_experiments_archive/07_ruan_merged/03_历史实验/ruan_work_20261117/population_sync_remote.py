"""Import immutable server metadata receipts into the local G run; never duplicate reads."""
from pathlib import Path
import sys,json,time,hashlib,tarfile,io,traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import run,download
ROOT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
REMOTE='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/population_parallel_20261117_v1'
spec=json.loads((ROOT/'remote_ownership.json').read_text())
incoming=ROOT/'remote_incoming';incoming.mkdir(exist_ok=True)
def save(name,value):
    p=ROOT/name;q=p.with_suffix(p.suffix+'.part');q.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');q.replace(p)
def allowed(split,k):return split in ('train','validation') and any(a<=k<=b for a,b in spec['ranges'].get(split,[]))
imported=set();errors=0
for split in ('train','validation'):
    for lo,hi in spec['ranges'].get(split,[]):
        for k in range(lo,hi+1):
            if (ROOT/'full'/split/f'{k:05d}.json').exists():imported.add(f'{split}/{k:05d}.json')
try:
 while True:
  try:
   export="""from pathlib import Path
import json,hashlib,tarfile,time,uuid
p=Path(REMOTE);known=set(KNOWN);pending=[]
for split in ['train','validation']:
 for f in sorted((p/'run_data/full'/split).glob('*.json')):
  rel=split+'/'+f.name
  if not f.name.endswith('_progress.json') and rel not in known:pending.append((f,rel))
selected=pending[:64];status=json.loads((p/'run_data/worker_status.json').read_text()) if (p/'run_data/worker_status.json').exists() else {'stage':'STARTING'}
result={'worker_status':status,'remaining_ready_files':len(pending),'files':{}}
if selected:
 t=p/('export_'+uuid.uuid4().hex+'.tar')
 with tarfile.open(t,'w') as z:
  for f,rel in selected:z.add(f,arcname=rel);result['files'][rel]=hashlib.sha256(f.read_bytes()).hexdigest()
 result.update({'tar':str(t),'tar_sha256':hashlib.sha256(t.read_bytes()).hexdigest()})
print(json.dumps(result))
""".replace('REMOTE',repr(REMOTE)).replace('KNOWN',repr(sorted(imported)))
   r=run('/root/miniconda3/bin/python -',export.encode('utf-8'));batch=json.loads(r.stdout)
   if batch['files']:
    local=incoming/'current_export.tar';download(batch['tar'],local)
    if hashlib.sha256(local.read_bytes()).hexdigest()!=batch['tar_sha256']:raise ValueError('Remote transfer hash mismatch')
    with tarfile.open(local) as z:
     for member in z.getmembers():
      rel=member.name;parts=Path(rel).parts
      if not member.isfile() or len(parts)!=2 or rel not in batch['files']:raise ValueError('Unexpected remote archive entry')
      split,name=parts;k=int(Path(name).stem)
      if not allowed(split,k):raise ValueError('Server shard outside assigned range')
      data=z.extractfile(member).read()
      if hashlib.sha256(data).hexdigest()!=batch['files'][rel]:raise ValueError('Remote receipt hash mismatch')
      value=json.loads(data);expected_name=f'forty_v1-{split}.tfrecord-{k:05d}-of-01024'
      if value['split']!=split or value['shard']!=expected_name or value.get('test_accessed') is not False:raise ValueError('Remote receipt scope mismatch')
      if value.get('header_crc_checked') is not True or not value.get('generation'):raise ValueError('Remote receipt integrity metadata missing')
      for row in value['rows']:
       if row['split']!=split or row['shard']!=expected_name or sum(row['px_c'+str(c)] for c in range(9))!=16384:raise ValueError('Remote sample fields invalid')
      target=ROOT/'full'/split/name;target.parent.mkdir(parents=True,exist_ok=True)
      if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=batch['files'][rel]:raise ValueError('Preserve differing local receipt')
      temp=target.with_suffix('.json.part');temp.write_bytes(data);temp.replace(target)
      save(str(target.relative_to(ROOT).with_name(target.stem+'_progress.json')),
          {'rows_done':len(value['rows']),'expected':len(value['rows']),'source':'server','requests':value['requests'],'bytes':value['downloaded_bytes']})
      imported.add(rel)
    cleanup='from pathlib import Path\np=Path('+repr(batch['tar'])+')\nassert p.parent==Path('+repr(REMOTE)+') and p.name.startswith("export_")\np.unlink()\n'
    run('/root/miniconda3/bin/python -',cleanup.encode('utf-8'));local.unlink()
   errors=0
   save('remote_sync_status.json',{'stage':'SYNCING','imported_shards':len(imported),'worker_status':batch['worker_status'],
       'updated_unix':time.time(),'official_test_accessed':False})
   if batch['worker_status']['stage']=='FAILED':raise RuntimeError('Remote worker reported failed assignment')
   total=sum(b-a+1 for ranges in spec['ranges'].values() for a,b in ranges)
   if len(imported)==total:
    save('remote_sync_status.json',{'stage':'ALL_ASSIGNED_SHARDS_IMPORTED','imported_shards':len(imported),
         'updated_unix':time.time(),'official_test_accessed':False});break
   if batch['remaining_ready_files']>len(batch['files']):continue
   time.sleep(20)
  except (ValueError,RuntimeError):raise
  except Exception as exc:
   errors+=1;save('remote_sync_status.json',{'stage':'CONNECTION_RETRY','error':repr(exc),'attempt':errors,'updated_unix':time.time()})
   if errors>=6:raise
   time.sleep(20)
except Exception as exc:
 save('remote_import_error.json',{'error':repr(exc),'updated_unix':time.time(),'official_test_accessed':False})
 traceback.print_exc();raise
