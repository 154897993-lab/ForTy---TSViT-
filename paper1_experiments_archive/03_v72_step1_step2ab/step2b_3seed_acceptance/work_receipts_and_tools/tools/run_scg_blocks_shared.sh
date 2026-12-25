#!/bin/bash
# Run the SCG block re-evaluation concurrently with Ruan-side training.
# Keeps batch size 32 (to match the frozen SCG metrics exactly), uses a single
# data-loader worker and low CPU/IO priority to limit interference.
set -euo pipefail

PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
OPS=/home/ubuntu/paper1-v72/step2b_ops
cd "$OPS"

trap 'echo "CHAIN_FAILED shared_scg $(date -u +%FT%TZ) line=$LINENO status=$?" >> "$OPS/wait_ruan_then_scg.log"' ERR

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '
}

NICE=(nice -n 19)
if command -v ionice >/dev/null 2>&1; then
  NICE=(nice -n 19 ionice -c3)
fi

FREE=$(free_mib)
if [ "$FREE" -lt 8192 ]; then
  echo "LOW_MEMORY free=${FREE}MiB refusing to start"
  exit 2
fi

echo "START $(date -u +%FT%TZ) batch=32 workers=1 shared=1 free=${FREE}MiB"
for spec in "step2a_seed20261113 20261113 A" "step2a_seed20261113 20261113 CAC" \
            "step2b_seed20261114 20261114 A" "step2b_seed20261114 20261114 CAC" \
            "step2b_seed20261115 20261115 A" "step2b_seed20261115 20261115 CAC"; do
  set -- $spec
  ROOT=/home/ubuntu/paper1-v72/$1
  SEED=$2
  GROUP=$3
  FREE=$(free_mib)
  if [ "$FREE" -lt 8192 ]; then
    echo "LOW_MEMORY free=${FREE}MiB before seed=$SEED group=$GROUP"
    exit 2
  fi
  echo "SCG_BLOCKS seed=$SEED group=$GROUP $(date -u +%FT%TZ) free=${FREE}MiB"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${NICE[@]}" "$PY" -u "$OPS/scg_block_eval.py" \
    --checkpoint "$ROOT/train/$GROUP/best.pt" \
    --val-manifest "$INPUTS/validation_manifest.csv" \
    --norm-stats "$INPUTS/norm_stats.json" \
    --data-root "$DATA" --storage tar_npz --batch-size 32 --workers 1 \
    --device cuda:0 --skip-sha256-check \
    --output "$ROOT/eval/SCG_blocks/$GROUP" \
    --reference "$ROOT/eval/SCG/$GROUP/scg_interface_check.json" \
    > "$ROOT/logs/SCG_blocks_shared_${GROUP}.log" 2>&1
  echo "SCG_BLOCKS_OK seed=$SEED group=$GROUP $(date -u +%FT%TZ)"
done
echo "ALL_DONE $(date -u +%FT%TZ)"
