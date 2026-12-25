#!/bin/bash
# Step 2C-3 seed 20261113 SCG-only evaluation on the A10G.
# usage: run_seed13_scg_a10g.sh <bottleneck|multiscale> [gate_threshold]
set -euo pipefail
MODE=${1:?usage: run_seed13_scg_a10g.sh <bottleneck|multiscale> [gate_threshold]}
TAU=${2:-0}
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
OUT=$WORK/train/M1_bottleneck_seed20261113
if [ "$MODE" = "multiscale" ]; then OUT=$WORK/train/M2_multiscale_seed20261113; fi
SCG=$WORK/scg/seed20261113_${MODE}_ep12
LOG=$WORK/logs
mkdir -p "$SCG" "$LOG"
echo "[seed13-scg] start mode=$MODE tau=$TAU $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/eval_scg_gated_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$SCG" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/scg_seed20261113_${MODE}.log" 2>&1
touch "$SCG/SCG_DONE"
echo "[seed13-scg] done $(date -u +%FT%TZ)"
