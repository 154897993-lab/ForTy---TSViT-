#!/usr/bin/env bash
# End-to-end AWS us-west-2 launcher for ForTy test_20148 real-cloud evaluation.
# Strict guardrails: read-only on TFRecords & frozen checkpoints; zero training.
set -euo pipefail

SHARD_PATTERN="${1:-/data/forty_v1/test-*.tfrecord}"
WORK_DIR="${2:-./run_20148}"
SAMPLE_N="${3:-3000}"   # 0 = all 20,148; 3000 = stratified 3,000 forest-bearing patches
WORKERS="${4:-64}"      # 64 on AWS us-west-2 (4 on residential proxy)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [Stage A] Indexing official ForTy test shards (read-only) ==="
python -u "${SCRIPT_DIR}/stageA_index_test20148.py" \
  --shard-pattern "${SHARD_PATTERN}" \
  --out-dir "${WORK_DIR}/stageA" \
  --sample-n "${SAMPLE_N}" \
  --forest-only

echo "=== [Stage B] Block-clustered STAC + ${WORKERS}-worker 1.28 km SCL stratification ==="
python -u "${SCRIPT_DIR}/stageB_block_stac_scl.py" \
  --index-dir "${WORK_DIR}/stageA" \
  --out-dir "${WORK_DIR}/stageB" \
  --workers "${WORKERS}" \
  --max-dates-per-slot 8

echo "=== [Stage C] Download 10-band cutouts + pinned OmniCloudMask 1.8.1 cross-check ==="
for MANIFEST in candidates_primary_2020.csv candidates_gapfill_2019_2021.csv candidates_clear_control_2020.csv; do
  if [ -s "${WORK_DIR}/stageB/${MANIFEST}" ]; then
    TAG="${MANIFEST%.csv}"
    python -u "${SCRIPT_DIR}/stageC_download_ocm_crosscheck.py" \
      --manifest-csv "${WORK_DIR}/stageB/${MANIFEST}" \
      --out-dir "${WORK_DIR}/stageC/${TAG}" \
      --workers 16 \
      --require-ocm-version 1.8.1
  fi
done

echo "=== [Stage D] Frozen-weight 4-experiment evaluation (Exp 1-4) ==="
if [ ! -f "${WORK_DIR}/eval_config.json" ]; then
  python -u "${SCRIPT_DIR}/stageD_eval_4exps_frozen.py" \
    --write-config-template "${WORK_DIR}/eval_config.json"
  echo "Created template ${WORK_DIR}/eval_config.json — fill the 12 frozen checkpoint paths and re-run Stage D."
else
  python -u "${SCRIPT_DIR}/stageD_eval_4exps_frozen.py" \
    --config "${WORK_DIR}/eval_config.json" \
    --out-dir "${WORK_DIR}/stageD"
fi
