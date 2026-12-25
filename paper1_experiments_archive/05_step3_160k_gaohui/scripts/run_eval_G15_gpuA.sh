#!/bin/bash
set -u
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
cd "$W" || exit 1
mkdir -p "$W/eval/G15" "$W/scg/G15"
echo "=== G15 EVAL START $(date -u +%FT%TZ) ==="
"$PY" "$W/scripts/eval_single_fast_2c1.py" --checkpoint "$W/train/G15/best.pt" --output "$W/eval/G15" \
  --val-manifest "$IN/validation_manifest.csv" --norm-stats "$IN/norm_stats.json" \
  --data-root "$DATA" --batch-size 8 --workers 4 --device cuda:0 > "$W/logs/G15_eval.log" 2>&1
echo "G15_EVAL_RC=$?"
echo "=== G15 SCG START $(date -u +%FT%TZ) ==="
"$PY" "$W/scripts/eval_scg_single_2c2.py" --checkpoint "$W/train/G15/best.pt" --output "$W/scg/G15" \
  --val-manifest "$IN/validation_manifest.csv" --norm-stats "$IN/norm_stats.json" \
  --data-root "$DATA" --batch-size 16 --workers 4 --device cuda:0 > "$W/logs/G15_scg.log" 2>&1
echo "G15_SCG_RC=$?"
echo "=== G15 EVAL DONE $(date -u +%FT%TZ) ==="
