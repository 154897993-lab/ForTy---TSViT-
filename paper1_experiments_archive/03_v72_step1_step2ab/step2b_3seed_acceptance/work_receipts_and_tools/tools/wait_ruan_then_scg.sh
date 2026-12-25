#!/bin/bash
# Wait for Ruan-side 2B to finish, then rerun the patched SCG block stats,
# rebuild the A/CAC acceptance package, and stage tarballs for download.
set -euo pipefail

OPS=/home/ubuntu/paper1-v72/step2b_ops
LOG="$OPS/wait_ruan_then_scg.log"
: > "$LOG"
exec >>"$LOG" 2>&1
trap 'echo "CHAIN_FAILED $(date -u +%FT%TZ) line=$LINENO status=$?"' ERR

echo "CHAIN_START $(date -u +%FT%TZ)"
DEADLINE=$(( $(date +%s) + 30*3600 ))
while ! grep -q '^ALL_DONE ' "$OPS/ruan_2b_driver.log"; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "CHAIN_FAILED timeout waiting for Ruan ALL_DONE"
    exit 3
  fi
  sleep 60
done
echo "RUAN_ALL_DONE_SEEN $(date -u +%FT%TZ)"

GPU_OK=0
for attempt in $(seq 1 120); do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)" ]; then
    sleep 60
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)" ]; then
      GPU_OK=1
      break
    fi
  fi
  sleep 30
done
if [ "$GPU_OK" != 1 ]; then
  echo "CHAIN_FAILED GPU still busy after Ruan ALL_DONE"
  exit 4
fi
echo "GPU_IDLE $(date -u +%FT%TZ)"

cd "$OPS"
bash run_scg_blocks.sh > "$OPS/scg_blocks_driver.log" 2>&1
echo "SCG_BLOCKS_ALL_DONE $(date -u +%FT%TZ)"
bash post_scg_blocks.sh
echo "CHAIN_DONE $(date -u +%FT%TZ)"
