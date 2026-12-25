"""Stop the D2 runner exactly when promotion_decision.json is complete.

Read-only except for SIGSTOP and a marker.  It never trains.  Running the
three deep-validation lanes in parallel afterwards avoids duplicate writes
because the original single-process runner is stopped first.
"""
import json
import os
import signal
import time

BASE = "/root/autodl-tmp/paper1_forty_unet/development/D2_direction_screen_20261118_v1"
PID = 21719
PROMOTION = os.path.join(BASE, "promotion_decision.json")
MARKER = os.path.join(BASE, "pause_at_promotion_marker.json")
FAILURE = os.path.join(BASE, "failure.json")
COMPLETION = os.path.join(BASE, "completion.json")


def write_marker(payload):
    tmp = MARKER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MARKER)


def main():
    while True:
        if os.path.exists(COMPLETION):
            write_marker({"status": "ALREADY_COMPLETED", "time": time.time()})
            return
        if os.path.exists(FAILURE):
            write_marker({"status": "FAILURE_PRESENT_NO_STOP", "time": time.time()})
            return
        if not os.path.exists(f"/proc/{PID}"):
            write_marker({"status": "PID_GONE", "pid": PID, "time": time.time()})
            return
        if os.path.exists(PROMOTION):
            try:
                with open(PROMOTION, encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or "promoted" not in data:
                    time.sleep(1)
                    continue
            except Exception:
                time.sleep(1)
                continue
            try:
                os.kill(PID, signal.SIGSTOP)
                stopped = True
            except ProcessLookupError:
                stopped = False
            write_marker({
                "status": "STOPPED_AT_PROMOTION" if stopped else "PID_GONE_AT_PROMOTION",
                "pid": PID,
                "stopped": stopped,
                "promotion_mtime": os.path.getmtime(PROMOTION),
                "time": time.time(),
            })
            return
        time.sleep(1)


if __name__ == "__main__":
    main()
