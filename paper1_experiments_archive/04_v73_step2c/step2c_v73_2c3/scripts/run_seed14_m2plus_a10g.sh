#!/bin/bash
# Step 2C-3 Track 1 expansion on the A10G: M2_plus seed 20261114,
# 24 epochs, fixed epoch_24.pt, then S0-S3 evaluation and SCG.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2b_seed20261114/train/A/best.pt
OUT=$WORK/train/M2_plus_seed20261114
EVAL=$WORK/eval/M2_plus_seed20261114_ep24
SCG=$WORK/scg/M2_plus_seed20261114_ep24
LOG=$WORK/logs
mkdir -p "$OUT" "$EVAL" "$SCG" "$LOG"
cd "$WORK"
echo "[seed14-m2plus] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode multiscale_plus --seed 20261114 \
  --epochs 24 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 --save-epochs 24 \
  >> "$LOG/train_M2plus_seed20261114.log" 2>&1
touch "$OUT/TRAIN_DONE"
echo "[seed14-m2plus] train done $(date -u +%FT%TZ); eval start"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_24.pt" --output "$EVAL" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_M2plus_seed20261114.log" 2>&1
touch "$EVAL/EVAL_DONE"
echo "[seed14-m2plus] eval done $(date -u +%FT%TZ); SCG start"
"$PY" -I "$WORK/scripts/eval_scg_gated_2c3.py" \
  --checkpoint "$OUT/epoch_24.pt" --output "$SCG" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/scg_M2plus_seed20261114.log" 2>&1
touch "$SCG/SCG_DONE"
echo "[seed14-m2plus] all done $(date -u +%FT%TZ)"
