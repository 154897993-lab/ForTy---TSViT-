#!/bin/bash
# Step 2C-3 M1 on the on-demand A10G: bottleneck adapter, seed 20261113.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/M1_bottleneck_seed20261113
EVAL=$WORK/eval/M1_bottleneck_seed20261113_ep12
LOG=$WORK/logs
mkdir -p "$OUT" "$EVAL" "$LOG"
cd "$WORK"
echo "[runner-m1] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode bottleneck --seed 20261113 \
  --epochs 12 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 \
  >> "$LOG/train_M1_seed20261113.log" 2>&1
touch "$OUT/TRAIN_DONE"
echo "[runner-m1] train done $(date -u +%FT%TZ); eval start"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$EVAL" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_M1_seed20261113.log" 2>&1
touch "$EVAL/EVAL_DONE"
echo "[runner-m1] eval done $(date -u +%FT%TZ)"
