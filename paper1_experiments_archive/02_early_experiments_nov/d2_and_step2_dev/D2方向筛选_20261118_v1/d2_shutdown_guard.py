"""Hard shutdown guard for the D2 development queue.

The user will shut the server down at 12 (midnight).  Deep validation must not
start.  The promotion watcher already stops the runner when promotion is
written; this guard is the fallback if screening is still running near the
deadline.  It only SIGSTOPs the runner and writes a marker; it never trains and
never starts a deep lane.
"""
import json
import os
import signal
import time

BASE = "/root/autodl-tmp/paper1_forty_unet/development/D2_direction_screen_20261118_v1"
PID = 21719
PROMOTION_MARKER = os.path.join(BASE, "pause_at_promotion_marker.json")
COMPLETION = os.path.join(BASE, "completion.json")
MARKER = os.path.join(BASE, "shutdown_deadline_marker.json")
DEADLINE = time.mktime(time.strptime("2026-11-18 23:58:00", "%Y-%m-%d %H:%M:%S"))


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
        if os.path.exists(PROMOTION_MARKER):
            write_marker({"status": "PROMOTION_WATCHER_ALREADY_STOPPED", "time": time.time()})
            return
        if not os.path.exists(f"/proc/{PID}"):
            write_marker({"status": "PID_GONE", "pid": PID, "time": time.time()})
            return
        if time.time() >= DEADLINE:
            try:
                os.kill(PID, signal.SIGSTOP)
                stopped = True
            except ProcessLookupError:
                stopped = False
            write_marker({
                "status": "STOPPED_AT_SHUTDOWN_DEADLINE" if stopped else "PID_GONE_AT_DEADLINE",
                "pid": PID,
                "stopped": stopped,
                "deadline": DEADLINE,
                "time": time.time(),
                "note": "screening may be incomplete; last.pt/history remain atomic",
            })
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
