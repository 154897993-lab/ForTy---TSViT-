#!/bin/bash
# Step 2C-3 zero-training gate-threshold evaluation on the A10G.
# usage: run_threshold_eval_a10g.sh <checkpoint> <threshold> <output_dir>
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
CKPT=${1:?checkpoint required}
TAU=${2:?threshold required}
OUT=${3:?output dir required}
LOG=$WORK/logs
mkdir -p "$OUT" "$LOG"
echo "[threshold-eval] ckpt=$CKPT tau=$TAU out=$OUT start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$CKPT" --output "$OUT" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/threshold_$(basename "$OUT").log" 2>&1
touch "$OUT/EVAL_DONE"
echo "[threshold-eval] done $(date -u +%FT%TZ)"
