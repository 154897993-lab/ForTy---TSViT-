#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
INIT=$WORK/train/CleanBN_a02_l10_seed20261113/best.pt
ANCHOR=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/OptionA1_g10_a01_lr5e5_5ep_seed20261113
EVAL_OUT=$WORK/eval/OptionA1_g10_a01_lr5e5_5ep_seed20261113

echo "[$(date -u +%FT%TZ)] START Option A1 (gamma=1.0, alpha=0.1, lr=5e-5->1e-5, mu=0, Clean-BN, 5ep, NO BN recal)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $INIT --anchor-ckpt $ANCHOR --output $OUT \
  --seed 20261113 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 1.0 --mu 0.0 \
  --cloud-teacher clean \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

echo "[$(date -u +%FT%TZ)] TRAIN DONE, eval ONLY epoch_5.pt (S0>=63.5 -> S1-S3)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_epoch5_gate_2c1f.py \
  --checkpoint $OUT/epoch_5.pt --name OptionA1_g10_a01_lr5e5 --output $EVAL_OUT \
  --s0-gate 63.5 --batch-size 8 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] ALL DONE Option A1"
