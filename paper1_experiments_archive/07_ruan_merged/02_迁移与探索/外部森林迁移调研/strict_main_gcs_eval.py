"""Evaluate any recovered sites and merge with the completed strict primary scan."""
import collections
import json
import time
from pathlib import Path
import eu_eval as e
import eu_summary

main=e.root/"strict_main_final"
gcs=e.root/"strict_main_gcs"
out=e.root/"strict_main_with_gcs"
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

def read_archive_plan():
    progress=gcs/"progress.jsonl"
    recovered={}
    if progress.exists():
        for line in progress.read_text().splitlines():
            if not line.endswith("]"):
                continue
            site,status,result,*_=json.loads(line)
            if status=="ok":
                recovered[site]=result
    return recovered

while True:
    extra=read_archive_plan()
    for site,plan in extra.items():
        target=out/(site+".json")
        if target.exists():
            continue
        offsets.update(plan.get("pc_offsets",{}))
        result=e.score(plan,e.load(plan))
        blob=json.dumps(result).encode()
        e.put("counts/"+site+".json",blob)
        target.write_bytes(blob)
        print("GCS_SCORED",site,flush=True)
    if (gcs/"scan_complete.json").is_file() and (main/"results.zip").is_file():
        from botocore.exceptions import ClientError
        try:
            archive=e.s3.head_object(Bucket=e.B,Key=e.P+"strict_main_final/final_receipt.json")
        except ClientError as err:
            if err.response["Error"]["Code"] not in ("404","NoSuchKey"):
                raise
        else:
            if set(extra)==set(read_archive_plan()):
                break
    time.sleep(45)
primary=json.loads((main/"plan.json").read_bytes())
new={site:plan for site,plan in extra.items() if site not in primary}
plan={**primary,**new}
for site in primary:
    (out/(site+".json")).write_bytes((main/(site+".json")).read_bytes())
summary=dict(sites=len(plan), recovered_sites=len(new), primary_sites=len(primary),
             pairs=sum(len(row["rows"]) for row in plan.values()),
             scenes=sum(len(row["inputs"]) for row in plan.values()),
             archive="Google Cloud public Sentinel-2 L2A", checked_in_archive=json.loads((gcs/"scan_complete.json").read_bytes())["checked"])
(out/"summary.json").write_text(json.dumps(summary))
(out/"plan.json").write_text(json.dumps(plan))
receipts=[]
def upload(name, blob):
    receipt=e.put(name,blob)
    receipts.append(receipt)
    return receipt
eu_summary.finish(out,plan,e.names,upload)
print("FINAL",summary,e.put("final_receipt.json",json.dumps(receipts).encode()),flush=True)
