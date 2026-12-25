#!/bin/bash
# Wait for A+CloudAug training to finish, then run the new CAC* S1-S3 block
# evaluation and the CloudAug full-F evaluation strictly serially on the A10G.
set -u
BASE=/home/ubuntu/paper1-v72/ext_v31_all/EXTRA_20261219
NV=/opt/dlami/nvme/ext_v31_all/EXTRA_20261219
PY=/home/ubuntu/paper1-v72/ext_v31_ocm_r/venv/bin/python
QLOG=$BASE/logs/queue_after_train.log
exec >> "$QLOG" 2>&1
echo "QUEUE_START $(date -u +%FT%TZ)"

# 1) Wait for training completion marker (or fail fast if process disappears)
while true; do
  if grep -q "TRAIN_DONE A+CloudAug" "$BASE/logs/train_cloudaug.log" 2>/dev/null; then
    echo "TRAIN_DONE_DETECTED $(date -u +%FT%TZ)"
    break
  fi
  if ! pgrep -f "scripts/train_cloudaug_20k.py" >/dev/null 2>&1; then
    echo "TRAIN_PROCESS_GONE_WITHOUT_DONE $(date -u +%FT%TZ)"
    exit 2
  fi
  sleep 20
done

cd "$BASE"
# 2) Quick smoke of CAC* blocks eval (2 workers, 1 shard each; GPU free now)
rm -rf /tmp/smoke_cacblocks
"$PY" scripts/eval_cacstar_blocks.py --out-dir /tmp/smoke_cacblocks --workers 2 --max-groups 1 > "$BASE/logs/eval_cacstar_blocks_smoke.log" 2>&1
RC=$?
echo "CAC_SMOKE_RC=$RC $(date -u +%FT%TZ)"
if [ "$RC" -ne 0 ]; then
  echo "CAC_SMOKE_FAIL"; exit 31
fi
rm -rf /tmp/smoke_cacblocks

# 3) Full CAC* three-seed S1-S3 block-confusion + four-bin rerun
rm -rf "$NV/cacstar_s1s3_blocks"
"$PY" scripts/eval_cacstar_blocks.py --out-dir "$NV/cacstar_s1s3_blocks" --workers 4 > "$BASE/logs/eval_cacstar_blocks.log" 2>&1
RC=$?
echo "CAC_EVAL_RC=$RC $(date -u +%FT%TZ)"
if [ "$RC" -ne 0 ]; then
  echo "CAC_EVAL_FAIL"; exit 32
fi
echo "CAC_EVAL_DONE $(date -u +%FT%TZ)"

# 4) CloudAug full-F evaluation (4 workers)
CKPT=$(ls "$NV"/train/A_CloudAug_s13/best.pt 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then echo "CLOUDAUG_CKPT_MISSING"; exit 41; fi
rm -rf "$NV/eval_A_CloudAug_s13"
"$PY" scripts/eval_extra_single_parallel.py --checkpoint "$CKPT" --name "A+CloudAug_s13" --out-dir "$NV/eval_A_CloudAug_s13" --expected-group A-CloudAug --workers 4 > "$BASE/logs/eval_cloudaug.log" 2>&1
RC=$?
echo "CLOUDAUG_EVAL_RC=$RC $(date -u +%FT%TZ)"
if [ "$RC" -ne 0 ]; then
  echo "CLOUDAUG_EVAL_FAIL"; exit 42
fi
echo "CLOUDAUG_EVAL_DONE $(date -u +%FT%TZ)"
echo "ALL_QUEUE_DONE $(date -u +%FT%TZ)"
