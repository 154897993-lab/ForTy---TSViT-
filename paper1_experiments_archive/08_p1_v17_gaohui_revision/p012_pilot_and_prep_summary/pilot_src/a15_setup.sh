#!/usr/bin/env bash
set -euo pipefail
R=/opt/dlami/nvme/p012_00109
OLD=a1_00109_20261229T1125Z_e8392f4c435d
NEW=a15_00109_20261229T1430Z_e8392f4c435d
# stop old watchdog (old run must be frozen read-only)
tmux kill-session -t spotwatch 2>/dev/null || true
sleep 1
# archive source snapshot before updating shared source
mkdir -p "$R/archive"
if [ ! -d "$R/archive/a1_src_$OLD" ]; then cp -a "$R/src" "$R/archive/a1_src_$OLD"; fi
# freeze old run read-only (owner loses write bits); preserve content
if [ -d "$R/runs/$OLD" ]; then chmod -R a-w "$R/runs/$OLD"; fi
mkdir -p "$R/runs/$NEW"/{state,outbox,ack,work,logs}
export R P012_R=$R RUN_ID=$NEW P012_RUN=$R/runs/$NEW
tmux new-session -d -s spotwatch_a15 "export P012_R=$R RUN_ID=$NEW RUN=$R/runs/$NEW; /usr/bin/python3 -u $R/src/spot_watch.py >> $R/runs/$NEW/logs/spot_watch.log 2>&1"
sleep 6
echo "=== NEW HEARTBEAT ==="; cat "$R/runs/$NEW/state/heartbeat.json"; echo
echo "=== TMUX ==="; tmux ls
echo "=== OLD DIR MODE ==="; ls -ld "$R/runs/$OLD" "$R/runs/$OLD/work"
