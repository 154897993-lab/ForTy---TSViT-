#!/bin/bash
# Step 2C-3 seed 20261114 on the on-demand A10G (train -> eval -> SCG).
# usage: run_seed14_a10g.sh <bottleneck|multiscale> [gate_threshold]
set -euo pipefail
MODE=${1:?usage: run_seed14_a10g.sh <bottleneck|multiscale> [gate_threshold]}
TAU=${2:-0}
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2b_seed20261114/train/A/best.pt
OUT=$WORK/train/seed20261114_${MODE}
EVAL=$WORK/eval/seed20261114_${MODE}_ep12
SCG=$WORK/scg/seed20261114_${MODE}_ep12
LOG=$WORK/logs
mkdir -p "$OUT" "$EVAL" "$SCG" "$LOG"
echo "[seed14] start mode=$MODE tau=$TAU $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode "$MODE" --seed 20261114 \
  --epochs 12 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 \
  >> "$LOG/train_seed20261114_${MODE}.log" 2>&1
touch "$OUT/TRAIN_DONE"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$EVAL" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_seed20261114_${MODE}.log" 2>&1
touch "$EVAL/EVAL_DONE"
"$PY" -I "$WORK/scripts/eval_scg_gated_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$SCG" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/scg_seed20261114_${MODE}.log" 2>&1
touch "$SCG/SCG_DONE"
echo "[seed14] all done $(date -u +%FT%TZ)"
