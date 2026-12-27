import json, time, os, datetime, collections
from pathlib import Path
print(datetime.datetime.now(datetime.timezone.utc))
for name in ['strict_main_rescreen','strict_main_gcs']:
 p=Path(name)/'progress.jsonl'
 rows={r[0]:r[1] for r in map(json.loads,p.read_text().splitlines())}
 print(name,len(rows),collections.Counter(rows.values()),'mtime',datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc))
 if name=='strict_main_rescreen': need=set(k for k,v in rows.items() if 'winter' in v)
 else:print('waiting',len(need-rows.keys()))
print(Path("strict-main-gcs.log").read_text().splitlines()[-4:])
