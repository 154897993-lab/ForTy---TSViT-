#!/bin/bash
# Supplemental queue to keep the GPU busy productively until ~07:10-07:30 CST:
# after the first queue (training -> CAC* S1-S3 blocks -> CloudAug eval) finishes,
# run unified 4-worker full-F (13 scenes, bins + 21,619-row block confusions + SCG)
# evaluations for frozen 160k A13-15, G13-15, CAC*13-15 weights, sequentially.
# Hard time cap prevents starting a model after 23:10 UTC (07:10 CST).
set -u
BASE=/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219
NV=/opt/dlami/nvme/ext_v31_all/EXTRA_20261219
OLD=/home/ubuntu/paper1-v72/ext_v31_ocm_r
PY=$OLD/venv/bin/python
QLOG=$BASE/logs/queue_fullf.log
exec >> "$QLOG" 2>&1
echo "FULLF_QUEUE_START $(date -u +%FT%TZ)"

while true; do
  if grep -q "ALL_QUEUE_DONE" "$BASE/logs/queue_after_train.log" 2>/dev/null; then
    echo "PREV_QUEUE_DONE $(date -u +%FT%TZ)"
    break
  fi
  if grep -qE "TRAIN_PROCESS_GONE|CAC_SMOKE_FAIL|CAC_EVAL_FAIL|CLOUDAUG_CKPT_MISSING|CLOUDAUG_EVAL_FAIL" "$BASE/logs/queue_after_train.log" 2>/dev/null; then
    echo "PREV_QUEUE_FAILED $(date -u +%FT%TZ)"
    exit 1
  fi
  sleep 30
done

cd "$BASE"
DEADLINE=$(date -u -d '2026-12-19 23:10:00' +%s)

run_one() {
  name="$1"; ckpt="$2"; group="$3"
  out="$NV/fullf_eval/$name"
  echo "RUN_START $name $(date -u +%FT%TZ)"
  rm -rf "$out"
  "$PY" scripts/eval_extra_single_parallel.py --checkpoint "$ckpt" --name "$name" \
    --out-dir "$out" --expected-group "$group" --workers 4 > "$BASE/logs/eval_fullf_$name.log" 2>&1
  rc=$?
  echo "RUN_END $name rc=$rc $(date -u +%FT%TZ)"
  if [ $rc -ne 0 ]; then
    echo "FULLF_FAIL $name"; exit 2
  fi
  if [ ! -f "$out/eval_summary.json" ] || [ ! -f "$out/block_confusions.csv" ] || [ ! -f "$out/cloud_mask_binned_metrics.json" ]; then
    echo "FULLF_OUTPUT_MISSING $name"; exit 3
  fi
}

run_one A13 "$OLD/weights/A13/best.pt" A
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER A13 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one A14 "$OLD/weights/A14/best.pt" A
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER A14 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one A15 "$OLD/weights/A15/best.pt" A
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER A15 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one G13 "$BASE/weights/G13/best.pt" G
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER G13 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one G14 "$BASE/weights/G14/best.pt" G
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER G14 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one G15 "$BASE/weights/G15/best.pt" G
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER G15 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one CACstar13 "$OLD/weights/CACstar13/epoch_5.pt" CAC
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER CACstar13 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one CACstar14 "$OLD/weights/CACstar14/epoch_5.pt" CAC
if [ "$(date -u +%s)" -ge "$DEADLINE" ]; then echo "FULLF_TIME_CAP_AFTER CACstar14 $(date -u +%FT%TZ)"; echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"; exit 0; fi
run_one CACstar15 "$OLD/weights/CACstar15/epoch_5.pt" CAC
echo "FULLF_QUEUE_DONE $(date -u +%FT%TZ)"
