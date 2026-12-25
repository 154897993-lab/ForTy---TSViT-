#!/bin/bash
# Optional tail task: after queue_fullf_extra finishes (or if G15 was not reached),
# run G15 full-F with 4 workers so the server stays usefully busy until ~07:50 CST.
set -u
BASE=/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219
NV=/opt/dlami/nvme/ext_v31_all/EXTRA_20261219
OLD=/home/ubuntu/paper1-v72/ext_v31_ocm_r
PY=$OLD/venv/bin/python
QLOG=$BASE/logs/queue_g15.log
exec >> "$QLOG" 2>&1
echo "G15_QUEUE_START $(date -u +%FT%TZ)"
while true; do
  if grep -q "FULLF_QUEUE_DONE" "$BASE/logs/queue_fullf.log" 2>/dev/null; then
    echo "FULLF_DONE_DETECTED $(date -u +%FT%TZ)"
    break
  fi
  if grep -qE "PREV_QUEUE_FAILED|FULLF_FAIL|FULLF_OUTPUT_MISSING" "$BASE/logs/queue_fullf.log" 2>/dev/null; then
    echo "FULLF_FAILED $(date -u +%FT%TZ)"; exit 1
  fi
  sleep 30
done
if grep -qE "FULLF_FAIL|FULLF_OUTPUT_MISSING" "$BASE/logs/queue_fullf.log" 2>/dev/null; then
  echo "SKIP_AFTER_FULLF_FAIL"; exit 1
fi
if [ -f "$NV/fullf_eval/G15/eval_summary.json" ]; then
  echo "G15_ALREADY_DONE $(date -u +%FT%TZ)"
  echo "G15_QUEUE_DONE $(date -u +%FT%TZ)"
  exit 0
fi
TARGET=$(date -u -d '2026-12-19 23:55:00' +%s)
if [ "$(date -u +%s)" -ge "$TARGET" ]; then
  echo "PAST_G15_DEADLINE $(date -u +%FT%TZ)"
  echo "G15_QUEUE_DONE $(date -u +%FT%TZ)"
  exit 0
fi
echo "RUN_START G15 $(date -u +%FT%TZ)"
rm -rf "$NV/fullf_eval/G15"
"$PY" scripts/eval_extra_single_parallel.py --checkpoint "$BASE/weights/G15/best.pt" --name G15 \
  --out-dir "$NV/fullf_eval/G15" --expected-group G --workers 4 > "$BASE/logs/eval_fullf_G15.log" 2>&1
rc=$?
echo "RUN_END G15 rc=$rc $(date -u +%FT%TZ)"
if [ $rc -eq 0 ] && [ -f "$NV/fullf_eval/G15/eval_summary.json" ]; then
  echo "G15_QUEUE_DONE $(date -u +%FT%TZ)"
else
  echo "G15_FAIL"; echo "G15_QUEUE_DONE $(date -u +%FT%TZ)"; exit 2
fi
