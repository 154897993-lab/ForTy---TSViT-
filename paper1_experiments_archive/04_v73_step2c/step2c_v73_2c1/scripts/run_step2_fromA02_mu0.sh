#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INIT=$WORK/train/CleanBN_a02_l10_seed20261113/best.pt
ANCHOR=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113
EVAL_OUT=$WORK/eval/Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113
BACKUP_HOST=ubuntu@184.73.81.241
BACKUP_KEY=/home/ubuntu/.ssh/id_ed25519_sync

mkdir -p $OUT $EVAL_OUT

echo "[$(date -u +%FT%TZ)] START Parallel Step 2 (Spot L4): FT from alpha=0.2 (5ep, alpha=0.1, gamma=0.5, mu=0.0 NO L2-SP, lr=5e-5->1e-5, Clean-BN + post-train BN recal)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $INIT --anchor-ckpt $ANCHOR --output $OUT \
  --seed 20261113 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
  --cloud-teacher clean --recal-last-bn \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $OUT/ $BACKUP_HOST:$OUT/ || true

echo "[$(date -u +%FT%TZ)] TRAIN + BN RECAL DONE, START Stage 1 S0 screen + Stage 2 S1-S3 eval"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_s0_then_cloud_2c1f.py \
  --train-dir $OUT --output $EVAL_OUT \
  --s0-threshold 63.33 --batch-size 8 --workers 4 --device cuda:0

rsync -az -e "ssh -i $BACKUP_KEY -o StrictHostKeyChecking=no" $EVAL_OUT/ $BACKUP_HOST:$EVAL_OUT/ || true
echo "[$(date -u +%FT%TZ)] ALL DONE Parallel Step 2"
