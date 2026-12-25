#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
OUT=$WORK/train/CleanBN_a02_l10_seed20261113
EVAL_OUT=$WORK/eval/CleanBN_a02_l10_seed20261113
BACKUP_HOST=ubuntu@184.73.81.241
BACKUP_KEY=/home/ubuntu/.ssh/id_ed25519_sync

mkdir -p $OUT $EVAL_OUT

# Background checkpoint backup loop to On-Demand server every 3 minutes (Spot safety!)
(
  while true; do
    sleep 180
    rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" \
      $OUT/ $BACKUP_HOST:$OUT/ >/dev/null 2>&1 || true
  done
) &
SYNC_PID=$!
trap "kill $SYNC_PID 2>/dev/null || true" EXIT

RESUME_FLAG=""
if [ -f "$OUT/last.pt" ]; then
  RESUME_FLAG="--resume"
fi

echo "[$(date -u +%FT%TZ)] START Group 2 Clean-BN alpha=0.2 lambda=1.0 seed=20261113 $RESUME_FLAG"
PYTHONUNBUFFERED=1 $PY $WORK/repo/train_v72.py \
  --group CAC --seed 20261113 --output $OUT $RESUME_FLAG \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest $INPUTS/train_20k.csv \
  --monitor-val-manifest $INPUTS/val_2000.csv \
  --select-val-manifest $INPUTS/validation_manifest.csv \
  --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch \
  --clean-bn --cloud-ce-weight 0.2 --kl-weight 1.0 --log-every 100

echo "[$(date -u +%FT%TZ)] TRAIN DONE, syncing train outputs to On-Demand server..."
rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $OUT/ $BACKUP_HOST:$OUT/

echo "[$(date -u +%FT%TZ)] START fast S0 + S1-S3 eval (NO SCG)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_single_fast_2c1.py \
  --checkpoint $OUT/best.pt --output $EVAL_OUT \
  --val-manifest $INPUTS/validation_manifest.csv \
  --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 8 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] EVAL DONE, syncing eval outputs to On-Demand server..."
rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $EVAL_OUT/ $BACKUP_HOST:$EVAL_OUT/
echo "[$(date -u +%FT%TZ)] ALL DONE Group 2"
