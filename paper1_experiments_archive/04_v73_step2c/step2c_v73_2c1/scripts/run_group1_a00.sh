#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
OUT=$WORK/train/CleanBN_a00_l10_seed20261113
EVAL_OUT=$WORK/eval/CleanBN_a00_l10_seed20261113

echo "[$(date -u +%FT%TZ)] START Group 1 Clean-BN alpha=0.0 lambda=1.0 seed=20261113"
PYTHONUNBUFFERED=1 $PY $WORK/repo/train_v72.py \
  --group CAC --seed 20261113 --output $OUT \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest $INPUTS/train_20k.csv \
  --monitor-val-manifest $INPUTS/val_2000.csv \
  --select-val-manifest $INPUTS/validation_manifest.csv \
  --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch \
  --clean-bn --cloud-ce-weight 0.0 --kl-weight 1.0 --log-every 100

echo "[$(date -u +%FT%TZ)] TRAIN DONE, START fast S0 + S1-S3 eval (NO SCG)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_single_fast_2c1.py \
  --checkpoint $OUT/best.pt --output $EVAL_OUT \
  --val-manifest $INPUTS/validation_manifest.csv \
  --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 8 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] ALL DONE Group 1"
