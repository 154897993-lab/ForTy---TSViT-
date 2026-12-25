#!/bin/bash
set -euo pipefail

CONTRACT_DIR="/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1"
PROTOCOL="$CONTRACT_DIR/pre3000_protocol_mainB_retry_30pct.json"
OUTPUT="/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train"
TRAINING_ROOT="/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_494ebd3"
PYTHON="/root/miniconda3/bin/python"
EXPECTED_PROTOCOL_SHA="0df6fdce67a1d9ee561c94eb3f62a5186c211d926dc8b1d67593bd2966439a81"
EXPECTED_WRAPPER_SHA="ca4ef525b4841ca146b1de76d223a6a7ef3544685fa8d36b8d8bbaa50bd809f6"
EXPECTED_MAIN_SHA="eb1b964d1bdcd6f362209b3e64739b0f8c39cff15398bd7a95623b3df5fe2a6f"
EXPECTED_DERIVED_SHA="6add2f55e600b5044df05606948b622f027eeed18d2d04892edd288321107f08"
PREFLIGHT_REPORT="$CONTRACT_DIR/preflight_report.json"
LAUNCH_RECEIPT="$CONTRACT_DIR/开跑回执.md"

check_sha() {
  local file="$1" expected="$2" label="$3"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" != "$expected" ]; then
    echo "SHA256 mismatch: $label ($file)" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    exit 2
  fi
}

check_sha "$PROTOCOL" "$EXPECTED_PROTOCOL_SHA" protocol
check_sha "$CONTRACT_DIR/P2_eval_wrapper_mainB_retry.json" "$EXPECTED_WRAPPER_SHA" wrapper
check_sha "$CONTRACT_DIR/P2_eval_contract_mainB_retry_v3.json" "$EXPECTED_MAIN_SHA" main_contract
check_sha "$CONTRACT_DIR/P2_derived_contract_mainB_retry_v3.json" "$EXPECTED_DERIVED_SHA" derived_contract

if [ ! -f "$PREFLIGHT_REPORT" ]; then
  echo "Missing preflight report: $PREFLIGHT_REPORT" >&2
  exit 3
fi
"$PYTHON" - "$PREFLIGHT_REPORT" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("fail_count") != 0 or report.get("rehearsal"):
    raise SystemExit("Preflight report is not a clean production pass")
PY
if [ ! -f "$LAUNCH_RECEIPT" ]; then
  echo "Missing launch receipt: $LAUNCH_RECEIPT" >&2
  exit 4
fi
if [ -e "$OUTPUT" ]; then
  echo "Output root already exists; refusing to overwrite: $OUTPUT" >&2
  exit 5
fi

mkdir -p "$(dirname "$OUTPUT")"
echo "START $(date --iso-8601=seconds)" | tee "$OUTPUT.start.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUTPUT.gpu.txt"
cd "$TRAINING_ROOT"
set +e
"$PYTHON" run_experiments.py --config "$PROTOCOL" --output "$OUTPUT" \
  --groups B_ind --seeds 20261113 20261114 20261115 --device cuda
code=$?
set -e
echo "END $(date --iso-8601=seconds) EXIT=$code" | tee "$OUTPUT.end.txt"
"$PYTHON" - "$OUTPUT" "$code" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
status = {"exit_code": int(sys.argv[2]), "output_root": str(root),
          "start": (root.parent / (root.name + ".start.txt")).read_text().strip() if (root.parent / (root.name + ".start.txt")).is_file() else None,
          "end": (root.parent / (root.name + ".end.txt")).read_text().strip() if (root.parent / (root.name + ".end.txt")).is_file() else None}
Path(str(root) + ".completion.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
exit "$code"
