#!/bin/bash
# Step 2C-3 Track 1 on the A10G: M2_plus (double residual blocks, wider mids),
# seed 20261113, 24 epochs, fixed final checkpoint epoch_24.pt.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/M2_plus_seed20261113
EVAL=$WORK/eval/M2_plus_seed20261113_ep24
LOG=$WORK/logs
mkdir -p "$OUT" "$EVAL" "$LOG"
cd "$WORK"
echo "[track1] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode multiscale_plus --seed 20261113 \
  --epochs 24 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 --save-epochs 24 \
  >> "$LOG/train_M2plus_seed20261113.log" 2>&1
touch "$OUT/TRAIN_DONE"
echo "[track1] train done $(date -u +%FT%TZ); eval start"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_24.pt" --output "$EVAL" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_M2plus_seed20261113.log" 2>&1
touch "$EVAL/EVAL_DONE"
echo "[track1] eval done $(date -u +%FT%TZ)"
