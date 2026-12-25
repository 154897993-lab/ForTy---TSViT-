#!/usr/bin/env bash
set -euo pipefail
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c1
OUT2C2=/home/ubuntu/paper1-v72/step2c_v73_2c2
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz

mkdir -p $OUT2C2/{train,eval,scg,logs}

# 1) Full eval_v72 (with block_confusions.csv) + SCG on LOCKED seed 20261113 winner (epoch_5)
CKPT13=$WORK/train/Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113/epoch_5.pt
echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261113 full eval_v72 + SCG"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_single_fast_2c1.py \
  --checkpoint $CKPT13 --output $OUT2C2/eval/CACstar_seed20261113_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 8 --workers 4 --device cuda:0
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_scg_single_2c2.py \
  --checkpoint $CKPT13 --output $OUT2C2/scg/CACstar_seed20261113_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 16 --workers 4 --device cuda:0

# 2) Seed 20261114: Stage 1 Clean-BN + alpha=0.2, lambda=1.0 (25 epochs)
S14_BASE=$OUT2C2/train/CleanBN_a02_l10_seed20261114
S14_FT=$OUT2C2/train/CACstar_FT_g05_a01_lr5e5_5ep_seed20261114
A14=/home/ubuntu/paper1-v72/step2b_seed20261114/train/A/best.pt

echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261114 Stage 1: Clean-BN alpha=0.2 (25 epochs)"
PYTHONUNBUFFERED=1 $PY $WORK/repo/train_v72.py \
  --group CAC --seed 20261114 --output $S14_BASE \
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

echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261114 Stage 2: Locked 5-epoch Clean-Anchored FT (g=0.5, a=0.1, lr=5e-5, mu=0)"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/train_anchored_2c1f.py \
  --init-ckpt $S14_BASE/best.pt --anchor-ckpt $A14 --output $S14_FT \
  --seed 20261114 --epochs 5 --lr 5e-5 --lr-min 1e-5 \
  --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
  --cloud-teacher clean \
  --batch-size 32 --workers 4 --device cuda:0 --log-every 100

echo "[$(date -u +%FT%TZ)] [2C-2] seed 20261114 Stage 3: Full eval_v72 + SCG on fixed epoch_5.pt"
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_single_fast_2c1.py \
  --checkpoint $S14_FT/epoch_5.pt --output $OUT2C2/eval/CACstar_seed20261114_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 8 --workers 4 --device cuda:0
PYTHONUNBUFFERED=1 $PY $WORK/scripts/eval_scg_single_2c2.py \
  --checkpoint $S14_FT/epoch_5.pt --output $OUT2C2/scg/CACstar_seed20261114_ep5 \
  --val-manifest $INPUTS/validation_manifest.csv --norm-stats $INPUTS/norm_stats.json \
  --data-root $DATA --batch-size 16 --workers 4 --device cuda:0

echo "[$(date -u +%FT%TZ)] ALL DONE 2C-2 A10G (seed 13 + seed 14)"
