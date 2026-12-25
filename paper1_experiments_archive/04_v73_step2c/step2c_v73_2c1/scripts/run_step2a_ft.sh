#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INIT=$WORK/train/CleanBN_a02_l10_seed20261113/best.pt
ANCHOR=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/FT_from_a02_a02_g05_lr1e4_seed20261113
EVAL_OUT=$WORK/eval/FT_from_a02_a02_g05_lr1e4_seed20261113

echo "[$(date -u +%FT%TZ)] START Step 2A FT from alpha=0.2 (alpha=0.2, gamma=0.5, mu=1e-4, lr=1e-4, 5ep)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $INIT --anchor-ckpt $ANCHOR --output $OUT \
  --seed 20261113 --epochs 5 --lr 1e-4 --lr-min 1e-5 \
  --alpha 0.2 --lam 1.0 --gamma 0.5 --mu 1e-4 \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

echo "[$(date -u +%FT%TZ)] TRAIN DONE, START single-pass eval of all 5 epochs (S0 + S1-S3)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_multi_ckpt_2c1f.py \
  --train-dir $OUT --output $EVAL_OUT --batch-size 8 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] ALL DONE Step 2A"
