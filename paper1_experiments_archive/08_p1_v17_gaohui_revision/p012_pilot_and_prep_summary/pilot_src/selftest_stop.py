#!/usr/bin/env python3
"""Isolated simulated-STOP rescue-chain self-test (never calls AWS interrupt APIs)."""
import os, sys, time, json, pathlib
sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common

def main():
    run = common.RUN
    state = run / "state"
    state.mkdir(parents=True, exist_ok=True)
    common.atomic_write_json(state / "heartbeat.json", {"utc_epoch": time.time(), "imds": "ok", "test": True})
    common.atomic_write_json(state / "cursor.json", {"next_cursor": 0, "completed_keys": []})
    completed = []
    for i in range(1, 6):
        if (state / "STOP.json").exists():
            break
        common.atomic_write_json(run / "work" / f"progress_{i}.json", {"item": i, "done": True})
        completed.append(i)
        common.atomic_write_json(state / "cursor.json", {"next_cursor": i, "completed_keys": completed})
        if i == 2 and not (state / "STOP.json").exists():
            # Simulated external interruption notice; isolated test run only.
            common.atomic_write_json(state / "STOP.json", {"reason": "simulated_test", "notice": "injected_by_self_test"})
            time.sleep(0.05)
    stop = (state / "STOP.json").exists()
    files = ["runs/" + common.RUN_ID + "/state/heartbeat.json",
             "runs/" + common.RUN_ID + "/state/cursor.json",
             "runs/" + common.RUN_ID + "/state/STOP.json"]
    for i in completed:
        files.append("runs/" + common.RUN_ID + f"/work/progress_{i}.json")
    rec = common.emit_packet("selftest_stop", files, record_count=len(completed),
                             completed_keys=completed, next_cursor=completed[-1] if completed else 0,
                             notes="isolated simulated STOP test; no AWS API called")
    print(json.dumps({"run_id": common.RUN_ID, "stop_detected": stop, "completed": completed, "packet": rec}))

if __name__ == "__main__":
    main()
