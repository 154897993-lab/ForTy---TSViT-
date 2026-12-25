#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INIT=$WORK/train/CleanBN_a02_l10_seed20261113/best.pt
ANCHOR=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/FT_from_a02_a01_g10_lr5e5_seed20261113
EVAL_OUT=$WORK/eval/FT_from_a02_a01_g10_lr5e5_seed20261113
BACKUP_HOST=ubuntu@184.73.81.241
BACKUP_KEY=/home/ubuntu/.ssh/id_ed25519_sync

mkdir -p $OUT $EVAL_OUT

echo "[$(date -u +%FT%TZ)] START Step 2B FT from alpha=0.2 (alpha=0.1, gamma=1.0, mu=1e-4, lr=5e-5, 5ep)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $INIT --anchor-ckpt $ANCHOR --output $OUT \
  --seed 20261113 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 1.0 --mu 1e-4 \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $OUT/ $BACKUP_HOST:$OUT/ || true

echo "[$(date -u +%FT%TZ)] TRAIN DONE, START single-pass eval of all 5 epochs (S0 + S1-S3)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_multi_ckpt_2c1f.py \
  --train-dir $OUT --output $EVAL_OUT --batch-size 8 --workers 4 --device cuda:0

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $EVAL_OUT/ $BACKUP_HOST:$EVAL_OUT/ || true
echo "[$(date -u +%FT%TZ)] ALL DONE Step 2B"
