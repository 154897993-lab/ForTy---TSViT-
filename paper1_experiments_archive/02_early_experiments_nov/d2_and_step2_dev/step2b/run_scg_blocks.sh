#!/bin/bash
# Re-run SCG evaluation with 1-degree block statistics for A/CAC x three seeds.
# Writes to <seed_root>/eval/SCG_blocks/<group>/ and verifies metrics against
# the original scg_interface_check.json. Does not modify the frozen repo.
set -euo pipefail

PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
INPUTS=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/paper1-v72-step2a/data_npz
OPS=/home/ubuntu/paper1-v72/step2b_ops
cd "$OPS"

if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]; then
  echo "GPU busy; refusing to start SCG block re-evaluation" >&2
  exit 2
fi

echo "START $(date -u +%FT%TZ)"
for spec in "step2a_seed20261113 20261113 A" "step2a_seed20261113 20261113 CAC" \
            "step2b_seed20261114 20261114 A" "step2b_seed20261114 20261114 CAC" \
            "step2b_seed20261115 20261115 A" "step2b_seed20261115 20261115 CAC"; do
  set -- $spec
  ROOT=/home/ubuntu/paper1-v72/$1
  SEED=$2
  GROUP=$3
  echo "SCG_BLOCKS seed=$SEED group=$GROUP $(date -u +%FT%TZ)"
  "$PY" -u "$OPS/scg_block_eval.py" \
    --checkpoint "$ROOT/train/$GROUP/best.pt" \
    --val-manifest "$INPUTS/validation_manifest.csv" \
    --norm-stats "$INPUTS/norm_stats.json" \
    --data-root "$DATA" --storage tar_npz --batch-size 32 --workers 4 \
    --device cuda:0 --skip-sha256-check \
    --output "$ROOT/eval/SCG_blocks/$GROUP" \
    --reference "$ROOT/eval/SCG/$GROUP/scg_interface_check.json" \
    > "$ROOT/logs/SCG_blocks_${GROUP}.log" 2>&1
  echo "SCG_BLOCKS_OK seed=$SEED group=$GROUP $(date -u +%FT%TZ)"
done
echo "ALL_DONE $(date -u +%FT%TZ)"
