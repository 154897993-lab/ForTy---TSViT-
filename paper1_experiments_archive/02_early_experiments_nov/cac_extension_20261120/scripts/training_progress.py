#!/usr/bin/env python
"""Summarize CAC training progress from the local watcher log (no SSH needed)."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LOG = Path(__file__).resolve().parents[1] / "evidence" / "training_watch_20261120.log"
TOTAL_SEEDS = 3
EPOCHS = 100


def main() -> int:
    if not LOG.is_file():
        print("ALERT: watcher log missing")
        return 2
    text = LOG.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"^=== (.+?) ===$", text, flags=re.M)
    # blocks: [prefix, ts1, body1, ts2, body2, ...]
    entries = []
    for i in range(1, len(blocks) - 1, 2):
        stamp = blocks[i].strip()
        body = blocks[i + 1]
        seeds = re.findall(
            r'\{"seed": "(\d+)", "epochs": (\d+), "last_epoch": (\d+), "last_seconds": ([\d.]+)',
            body,
        )
        if seeds:
            for seed, epochs, last_epoch, seconds in seeds:
                entries.append({
                    "stamp": stamp, "seed": seed, "epochs": int(epochs),
                    "epoch": int(last_epoch), "seconds": float(seconds),
                })
        if "COMPLETION_EXISTS" in body:
            entries.append({"stamp": stamp, "complete": True})
        if "pid_alive=no" in body:
            entries.append({"stamp": stamp, "gone": True})

    if not entries:
        print("ALERT: no parseable status in watcher log")
        return 2
    last = entries[-1]
    try:
        last_ts = datetime.fromisoformat(last["stamp"])
    except Exception:
        last_ts = None
    if last_ts and datetime.now(last_ts.tzinfo) - last_ts > timedelta(minutes=45):
        print(f"ALERT: watcher log stale since {last['stamp']}")
        return 2
    if last.get("complete"):
        print("COMPLETE: training completion marker present")
        return 0
    if last.get("gone"):
        print("ALERT: training process gone without completion marker")
        return 2

    recent = [e["seconds"] for e in entries if "seconds" in e]
    # unique epoch seconds across repeated ten-minute polls
    unique = []
    seen = set()
    for e in entries:
        key = (e.get("seed"), e.get("epoch"), e.get("seconds"))
        if "seconds" in e and key not in seen:
            seen.add(key)
            unique.append(e["seconds"])
    sample = unique[-5:] if unique else recent[-5:]
    mean_seconds = sum(sample) / len(sample) if sample else None
    current_seed = last["seed"]
    current_epoch = last["epoch"]
    done_seeds = 0
    # seeds are sequential; a seed with 100 epochs is done
    for e in entries:
        if e.get("seed") != current_seed and e.get("epochs", 0) >= EPOCHS:
            done_seeds = max(done_seeds, 1)
    # simpler: infer from seed index
    order = ["20261113", "20261114", "20261115"]
    if current_seed in order:
        done_seeds = order.index(current_seed)
    remaining = TOTAL_SEEDS * EPOCHS - done_seeds * EPOCHS - current_epoch
    if mean_seconds:
        eta = datetime.now().astimezone() + timedelta(seconds=remaining * mean_seconds)
        eta_text = eta.strftime("%Y-%m-%d %H:%M")
        total_hours = (done_seeds * EPOCHS + current_epoch) * mean_seconds / 3600
        projected_total = TOTAL_SEEDS * EPOCHS * mean_seconds / 3600
    else:
        eta_text = "NA"
        projected_total = None
        total_hours = None
    mean_text = f"{mean_seconds:.1f}s" if mean_seconds is not None else "NA"
    line = (f"CAC progress: seed {current_seed} epoch {current_epoch}/100; "
            f"last{len(sample)} mean {mean_text}; remaining {remaining} epochs; ETA {eta_text}")
    if projected_total is not None:
        line += f"; projected 3-seed training {projected_total:.2f} GPU-h"
        if projected_total > 14.0:
            line += "; ALERT: projected above 14 GPU-h, evaluate stopping at an epoch boundary"
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
