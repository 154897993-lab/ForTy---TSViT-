"""Retry unreadable observations during the strict four-season scan."""
import collections
import concurrent.futures
import json
import time
from pathlib import Path

import eu_strict_main_rescreen as main

out = main.OUT
reports = out / "retry_audit.jsonl"
completed = {}
if reports.exists():
    for line in reports.read_text().splitlines():
        try:
            result = json.loads(line)
            completed[result[0]] = result
        except json.JSONDecodeError:
            continue
while True:
    snapshot = json.loads((out / "audit.json").read_bytes())
    candidates = [
        site for site, result in snapshot.items()
        if (result[1].startswith("unresolved_") or result[1] == "error")
        and site not in completed
    ]
    if candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers, reports.open("a") as fp:
            for result in workers.map(main.rescreen, candidates):
                completed[result[0]] = result
                fp.write(json.dumps(result) + "\n")
                fp.flush()
        main.cloud.put("retry_audit.jsonl", reports.read_bytes(), True)
        print("RETRIED",len(completed),dict(collections.Counter(x[1] for x in completed.values())),flush=True)
    if json.loads((out / "summary.json").read_bytes())["scan_finished"]:
        break
    time.sleep(90)

(out / "retry_complete.json").write_text(json.dumps(sorted(completed)))
with_receipt = out / "final_receipt.json"
if not with_receipt.exists():
    key = main.cloud.prefix + "final_receipt.json"
    from botocore.exceptions import ClientError
    while True:
        try:
            blob = main.cloud.s3.get_object(Bucket=main.cloud.bucket, Key=key)["Body"].read()
            receipts = json.loads(blob)
            assert any(receipt[0].endswith("/results.zip") for receipt in receipts)
            with_receipt.write_bytes(blob)
            break
        except ClientError as err:
            if err.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
            time.sleep(60)
