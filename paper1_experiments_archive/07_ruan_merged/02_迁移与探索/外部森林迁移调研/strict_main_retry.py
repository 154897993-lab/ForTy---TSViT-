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
