#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
ANCHOR=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/Step3_FT_fromA_a00_pAteacher_g05_mu1e4_6ep_seed20261113
EVAL_OUT=$WORK/eval/Step3_FT_fromA_a00_pAteacher_g05_mu1e4_6ep_seed20261113

echo "[$(date -u +%FT%TZ)] START Priority Step 3: FT from A (6ep, alpha=0.0, frozen p_A cloud teacher, gamma=0.5, mu=1e-4, lr=1e-4->1e-5, Clean-BN + post-train BN recal)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $ANCHOR --anchor-ckpt $ANCHOR --output $OUT \
  --seed 20261113 --epochs 6 --lr 1e-4 --lr-min 1e-5 \
  --alpha 0.0 --lam 1.0 --gamma 0.5 --mu 1e-4 \
  --cloud-teacher anchor --recal-last-bn \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

echo "[$(date -u +%FT%TZ)] TRAIN + BN RECAL DONE, START Stage 1 S0 screen + WiSE-FT + Stage 2 S1-S3 eval"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_s0_then_cloud_2c1f.py \
  --train-dir $OUT --output $EVAL_OUT --wiseft-anchor $ANCHOR \
  --s0-threshold 63.33 --batch-size 8 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] ALL DONE Priority Step 3"
