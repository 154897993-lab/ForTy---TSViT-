#!/bin/bash
# Step 2B Ruan side: G / DualSup for seeds 20261114 and 20261115 + A+R for each seed.
# Same locked instance, frozen repo c508076, same inputs/data as Step 2A/2B high side.
set -euo pipefail

REPO=/home/ubuntu/paper1-v72/step2a_seed20261113/repo
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python

cd "$REPO"
echo "START $(date -u +%FT%TZ)"

# Refuse to start if the GPU is already busy.
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]; then
  echo "GPU is busy; stop other jobs before starting Ruan 2B." >&2
  exit 2
fi

for seed in 20261114 20261115; do
  ROOT=/home/ubuntu/paper1-v72/step2b_seed${seed}
  mkdir -p "$ROOT/logs" "$ROOT/eval/SCG"
  if [ ! -f "$ROOT/eval/A/S0_predictions/index.csv" ]; then
    echo "Missing high-side A S0 cache for seed $seed" >&2
    exit 3
  fi

  for group in G DualSup; do
    echo "TRAIN seed=$seed group=$group $(date -u +%FT%TZ)"
    "$PY" -u train_v72.py --group "$group" --seed "$seed" --epochs 25 \
      --batch-size 32 --eval-batch-size 32 --precision float32 --workers 4 \
      --lr 0.001 --lr-min 0.00001 --kl-warmup-mode epoch --device cuda:0 \
      --storage tar_npz --data-root "$DATA" \
      --train-manifest "$INPUTS/train_20k.csv" \
      --monitor-val-manifest "$INPUTS/val_2000.csv" \
      --select-val-manifest "$INPUTS/validation_manifest.csv" \
      --norm-stats "$INPUTS/norm_stats.json" --skip-sha256-check \
      --output "$ROOT/train/$group" --log-every 20 \
      > "$ROOT/logs/ruan_${group}_TRAIN.log" 2>&1

    echo "EVAL seed=$seed group=$group $(date -u +%FT%TZ)"
    "$PY" -u eval_v72.py --checkpoint "$ROOT/train/$group/best.pt" \
      --val-manifest "$INPUTS/validation_manifest.csv" \
      --norm-stats "$INPUTS/norm_stats.json" --data-root "$DATA" \
      --storage tar_npz --batch-size 32 --workers 4 --device cuda:0 --skip-sha256-check \
      --output "$ROOT/eval/$group" > "$ROOT/logs/ruan_${group}_EVAL.log" 2>&1

    echo "SCG seed=$seed group=$group $(date -u +%FT%TZ)"
    "$PY" -u eval_scg_v72.py --checkpoint "$ROOT/train/$group/best.pt" \
      --val-manifest "$INPUTS/validation_manifest.csv" \
      --norm-stats "$INPUTS/norm_stats.json" --data-root "$DATA" \
      --storage tar_npz --batch-size 32 --workers 4 --device cuda:0 --skip-sha256-check \
      --output "$ROOT/eval/SCG/$group" > "$ROOT/logs/ruan_${group}_SCG.log" 2>&1
  done

  echo "A+R seed=$seed $(date -u +%FT%TZ)"
  "$PY" -u eval_ar_v72.py --checkpoint "$ROOT/train/A/best.pt" \
    --val-manifest "$INPUTS/validation_manifest.csv" \
    --norm-stats "$INPUTS/norm_stats.json" --data-root "$DATA" \
    --storage tar_npz --batch-size 32 --workers 4 --device cuda:0 --skip-sha256-check \
    --s0-preds-dir "$ROOT/eval/A/S0_predictions" --verify-s0-preds \
    --output "$ROOT/eval/A_plus_R" > "$ROOT/logs/ruan_A_plus_R.log" 2>&1

  echo "SEED_${seed}_DONE $(date -u +%FT%TZ)"
done

echo "ALL_DONE $(date -u +%FT%TZ)"
