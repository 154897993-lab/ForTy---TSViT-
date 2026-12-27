"""Evaluate any recovered sites and merge with the completed strict primary scan."""
import collections
import json
import time
from pathlib import Path
import eu_eval as e
import eu_summary

main=e.root/"strict_main_rescreen"
out=e.root/"strict_main_final"
out.mkdir(exist_ok=True)
e.out=out
weights=(e.root/"zero_v1/weights.json").read_bytes()
records=json.loads(weights)
assert set(records)==set(e.names) and len(records)==9
for name, (filename, sha, _, _) in records.items():
    assert e.sha(Path(filename).read_bytes())==sha and not e.E.M[name].training
(out/"weights.json").write_bytes(weights)
original_offset=e.offset
offsets={}
e.offset=lambda url: offsets[url] if url in offsets else original_offset(url)
print("GPU",e.E.torch.cuda.get_device_name(),"original weights verified",flush=True)

def read_retries():
    path=main/"retry_audit.jsonl"
    if not path.exists():
        return {}
    return {row[0]:row for row in (json.loads(line) for line in path.read_text().splitlines() if line.endswith("]"))}

while True:
    retries=read_retries()
    primary=json.loads((main/"plan.json").read_bytes())
    for site,row in retries.items():
        target=out/(site+".json")
        if row[1]!="ok" or target.exists() or site in primary:
            continue
        plan=row[2]
        offsets.update(plan.get("pc_offsets",{}))
        result=e.score(plan,e.load(plan))
        blob=json.dumps(result).encode()
        e.put("counts/"+site+".json",blob)
        target.write_bytes(blob)
        print("RECOVERED_AND_SCORED",site,flush=True)
    if (main/"retry_complete.json").is_file() and (main/"final_receipt.json").is_file():
        assert set(retries)==set(json.loads((main/"retry_complete.json").read_bytes()))
        break
    time.sleep(60)
new={site:r[2] for site,r in retries.items() if r[1]=="ok" and site not in primary}
plan={**primary,**new}
for site in primary:
    (out/(site+".json")).write_bytes((main/(site+".json")).read_bytes())
summary=dict(sites=len(plan), recovered_sites=len(new), primary_sites=len(primary),
             pairs=sum(len(row["rows"]) for row in plan.values()),
             scenes=sum(len(row["inputs"]) for row in plan.values()),
             retry_status=dict(collections.Counter(r[1] for r in retries.values())))
(out/"summary.json").write_text(json.dumps(summary))
(out/"plan.json").write_text(json.dumps(plan))
receipts=[]
def upload(name, blob):
    receipt=e.put(name,blob)
    receipts.append(receipt)
    return receipt
eu_summary.finish(out,plan,e.names,upload)
print("FINAL",summary,e.put("final_receipt.json",json.dumps(receipts).encode()),flush=True)
