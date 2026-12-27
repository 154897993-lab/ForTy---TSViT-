from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
script=Path(sys.argv[1])
r=s.run('/root/miniconda3/bin/python -',script.read_bytes(),check=False)
folder=Path(__file__).parent/'34_P2正式评估_20261118_v1';folder.mkdir(exist_ok=True)
(folder/(script.stem+'.stdout')).write_bytes(r.stdout)
(folder/(script.stem+'.stderr')).write_bytes(r.stderr)
if r.returncode:
 print(r.stderr.decode('utf-8','replace'));raise SystemExit(r.returncode)
data=json.loads(r.stdout)
(folder/(script.stem+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
if 'json_files' in data:
 print(json.dumps({'runs':data['runs'],'json_files':[x['path'] for x in data['json_files']],'processes':data['processes']},ensure_ascii=False))
elif 'derived' in data and 'log_tail' in data:
 print(json.dumps({'derived':data['derived'],'log_tail':data['log_tail'],'processes':data.get('processes',[])},ensure_ascii=False))
else:print(json.dumps(data,ensure_ascii=False))
