#!/bin/bash
set -euo pipefail
CONTRACT_DIR="/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"
OUTPUT="/root/autodl-tmp/paper1_forty_unet/results/cac_20261120_v1/train"
TRAINING_ROOT="/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1"
PYTHON="/root/miniconda3/bin/python"
RELEASE="$CONTRACT_DIR/leader_release.json"
PREFLIGHT="$CONTRACT_DIR/preflight_report.json"

[ -f "$RELEASE" ] || { echo "Missing leader_release.json; training is not released" >&2; exit 10; }
[ -f "$PREFLIGHT" ] || { echo "Missing preflight_report.json" >&2; exit 11; }
"$PYTHON" - "$RELEASE" "$PREFLIGHT" <<'PY'
import json,sys
release=json.load(open(sys.argv[1],encoding="utf-8"))
report=json.load(open(sys.argv[2],encoding="utf-8"))
if release.get("release") is not True or release.get("scope") != "P2_PRE3000_CAC_20261120_V1":
    raise SystemExit("Leader release is absent or out of scope")
if report.get("fail_count") != 0:
    raise SystemExit("Preflight is not clean")
PY
if [ -e "$OUTPUT" ]; then echo "Output root exists; refusing overwrite" >&2; exit 12; fi
mkdir -p "$(dirname "$OUTPUT")"
echo "START $(date --iso-8601=seconds)" | tee "$OUTPUT.start.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT.gpu.txt"
cd "$TRAINING_ROOT"
set +e
"$PYTHON" run_experiments.py --config "$CONTRACT_DIR/pre3000_protocol_cac_20261120.json" --output "$OUTPUT" \
  --groups CAC --seeds 20261113 20261114 20261115 --device cuda
code=$?
set -e
echo "END $(date --iso-8601=seconds) EXIT=$code" | tee "$OUTPUT.end.txt"
exit "$code"
