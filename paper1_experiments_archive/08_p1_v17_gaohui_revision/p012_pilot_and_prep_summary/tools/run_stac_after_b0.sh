#!/bin/bash
set -u
START=$1
END=$2
PY=$3
WORKERS=${4:-5}
PREP=/opt/dlami/nvme/p012_stageB_prep
DONE="$PREP/state/done_$(printf '%05d' "$START")_$(printf '%05d' "$END").json"
while [ ! -f "$DONE" ]; do
  sleep 15
done
echo "[chain $(date -u +%FT%TZ)] b0_stream done detected; starting STAC range $START-$END"
exec "$PY" -u "$PREP/tools/b0_stac.py" --start "$START" --end "$END" --workers "$WORKERS" --bundle-every 32
