from pathlib import Path
import json,collections,subprocess,datetime
print(datetime.datetime.now(datetime.timezone.utc))
main=Path("strict_main_rescreen")
gcs=Path("strict_main_gcs")
final=Path("strict_main_with_gcs")
def rows(path):
 return {r[0]:r for r in (json.loads(x) for x in path.read_text().splitlines() if x.endswith("]"))} if path.exists() else {}
print((main/"summary.json").read_text())
plans=json.loads((main/"plan.json").read_text())
for p in [main/"progress.jsonl",main/"retry_audit.jsonl",gcs/"progress.jsonl"]:
 d=rows(p)
 print(p,len(d),collections.Counter(r[1] for r in d.values()))
 new={x:r[2] for x,r in d.items() if r[1]=="ok" and x not in plans}
 print("additional",len(new),sum(len(r['inputs']) for r in new.values()))
 plans.update(new)
def valid(site):
 for p in [final,Path("strict_main_final"),main]:
  f=p/(site+".json")
  if f.exists():
   m=json.loads(f.read_bytes())["metrics"]
   return all(len(m[k])==9 for k in ("clear","cloudy","covered"))
 return False
done={x:r for x,r in plans.items() if valid(x)}
for name,ss in [('eligible',plans),('completed',done)]:
 print(name,len(ss),len({(s,d) for s,r in ss.items() for d in r["inputs"]}),sum(len(r["rows"]) for r in ss.values()))
print("pending",sorted(plans.keys()-done.keys())[:15])
for log in ['strict-main-gcs.log','strict-main-gcs-eval.log','strict-main-gpu.log','strict-main-retry-eval.log']:
 print(log,Path(log).read_text().splitlines()[-3:].__str__()[:450])
print('final', (final/'results.zip').exists(),(gcs/'scan_complete.json').exists())
subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv'])
subprocess.run(['pgrep','-af','^.*python.* [es][ut].*strict_main|^python3 -u strict_main_gcs.py|^/home/ubuntu/.*python -u strict_main_gcs_eval.py'])
