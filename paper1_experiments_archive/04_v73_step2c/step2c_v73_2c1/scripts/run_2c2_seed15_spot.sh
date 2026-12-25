#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
OUT2C2=/home/ubuntu/paper1-v72/step2c_v73_2c2
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
BACKUP_HOST=ubuntu@184.73.81.241
BACKUP_KEY=/home/ubuntu/.ssh/id_ed25519_sync

S15_BASE=$OUT2C2/train/CleanBN_a02_l10_seed20261115
S15_FT=$OUT2C2/train/CACstar_FT_g05_a01_lr5e5_5ep_seed20261115
A15=/home/ubuntu/paper1-v72/step2b_seed20261115/train/A/best.pt

mkdir -p $S15_BASE $S15_FT $OUT2C2/eval/CACstar_seed20261115_ep5 $OUT2C2/scg/CACstar_seed20261115_ep5 $OUT2C2/logs

# Background checkpoint backup loop to On-Demand server every 3 minutes (Spot safety!)
(
  while true; do
    sleep 180
    rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" \
      $OUT2C2/train/ $BACKUP_HOST:$OUT2C2/train/ >/dev/null 2>&1 || true
  done
) &
SYNC_PID=$!
trap "kill $SYNC_PID 2>/dev/null || true" EXIT

RESUME_FLAG=""
if [ -f "$S15_BASE/last.pt" ] && [ ! -f "$S15_BASE/best.pt" ]; then
  RESUME_FLAG="--resume"
fi

if [ ! -f "$S15_BASE/best.pt" ]; then
  echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261115 Stage 1: Clean-BN alpha=0.2 (25 epochs) $RESUME_FLAG"
  PYTHONUNBUFFERED=1 $PY $WORK/repo/train_v72.py \
    --group CAC --seed 20261115 --output $S15_BASE $RESUME_FLAG \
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
fi

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $S15_BASE/ $BACKUP_HOST:$S15_BASE/ || true

echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261115 Stage 2: Locked 5-epoch Clean-Anchored FT (g=0.5, a=0.1, lr=5e-5, mu=0)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $S15_BASE/best.pt --anchor-ckpt $A15 --output $S15_FT \
  --seed 20261115 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
  --cloud-teacher clean \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $S15_FT/ $BACKUP_HOST:$S15_FT/ || true

echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261115 Stage 3: Full eval_v72 + SCG on fixed epoch_5.pt"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_single_fast_2c1.py \
  --checkpoint $S15_FT/epoch_5.pt --output $OUT2C2/eval/CACstar_seed20261115_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 8 --workers 4 --device cuda:0
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_scg_single_2c2.py \
  --checkpoint $S15_FT/epoch_5.pt --output $OUT2C2/scg/CACstar_seed20261115_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 16 --workers 4 --device cuda:0

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $OUT2C2/eval/ $BACKUP_HOST:$OUT2C2/eval/ || true
rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $OUT2C2/scg/ $BACKUP_HOST:$OUT2C2/scg/ || true
echo "[$(date -u +%FT%TZ)] ALL DONE 2C-2 Spot L4 (seed 15)"
