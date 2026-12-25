#!/usr/bin/env bash
# Step3 160k 40k/80k fastcheck watcher (CPU-only, safe while GPU training runs).
# v1.1: per-target thresholds, rule=none, optional ref-model delta annotation.
# Usage:
#   watch_fastcheck_160k.sh TRAIN_DIR OUT_DIR TAG SPEC THRESHOLD RULE TRAIN_PID PIPE_DIR [REF_TAG]
#   SPEC      : "8:40k,16:80k"  or per-target "8:40k:63.36,16:80k:67.31"
#   THRESHOLD : global S0 percent threshold (used when entry has no own threshold)
#   RULE      : stop | report | none
#   REF_TAG   : optional model id (e.g. A13); after fastcheck, add ref_S0 and
#               delta_vs_ref_pp to the fastcheck JSON when REF_TAG_<label>.json exists.
# Watches TRAIN_DIR/last.pt; at each target epoch copies the checkpoint and runs
# fastcheck_160k.py with --device cpu on val_2000.csv (S0 + F_cloud).
set -u

TRAIN_DIR=$1
OUT_DIR=$2
TAG=$3
SPEC=$4
THRESHOLD=$5
RULE=$6
TRAIN_PID=$7
PIPE_DIR=$8
REF_TAG=${9:-}

PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
FASTCHECK=/home/ubuntu/paper1-v72/step3_160k_gaohui/scripts/fastcheck_160k.py
mkdir -p "$OUT_DIR"
WLOG="$OUT_DIR/${TAG}_watcher.log"

echo "[$(date -u +%FT%TZ)] watcher start tag=$TAG spec=$SPEC global_threshold=$THRESHOLD rule=$RULE ref=$REF_TAG pid=$TRAIN_PID" >> "$WLOG"

read_epoch() {
  "$PY" - "$TRAIN_DIR/last.pt" <<'PY' 2>/dev/null || echo 0
import sys, torch
try:
    c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    print(int(c.get("epoch", 0)))
except Exception:
    print(0)
PY
}

annotate_ref() { # $1 = out_json, $2 = ref_json, $3 = ref tag
  "$PY" - "$1" "$2" "$3" <<'PY' 2>/dev/null || true
import json, os, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
ref = json.load(open(sys.argv[2], encoding="utf-8"))
d["ref_model"] = sys.argv[3]
d["ref_S0"] = ref.get("S0")
try:
    d["delta_vs_ref_pp"] = round(float(d["S0"]) - float(ref["S0"]), 3)
except Exception:
    d["delta_vs_ref_pp"] = None
tmp = sys.argv[1] + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(d, f, ensure_ascii=False, indent=2)
os.replace(tmp, sys.argv[1])
PY
}

while true; do
  if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    echo "[$(date -u +%FT%TZ)] training pid $TRAIN_PID gone; watcher exit" >> "$WLOG"
    exit 0
  fi
  if [ -f "$TRAIN_DIR/last.pt" ]; then
    epoch=$(read_epoch)
    IFS=',' read -ra PAIRS <<< "$SPEC"
    for pair in "${PAIRS[@]}"; do
      IFS=':' read -r target label target_thr <<< "$pair"
      threshold=${target_thr:-$THRESHOLD}
      out_json="$OUT_DIR/${TAG}_${label}.json"
      attempted="$OUT_DIR/${TAG}_${label}.attempted"
      if [ -f "$out_json" ]; then continue; fi
      if [ -f "$attempted" ]; then continue; fi
      if [ "$epoch" -ge "$target" ] 2>/dev/null; then
        if [ "$epoch" -ne "$target" ]; then
          echo "[$(date -u +%FT%TZ)] MISS target $target (current epoch $epoch); no snapshot taken" >> "$WLOG"
          touch "$attempted"
          continue
        fi
        snapshot="$OUT_DIR/${TAG}_${label}.pt"
        cp -f "$TRAIN_DIR/last.pt" "$snapshot"
        echo "[$(date -u +%FT%TZ)] snapshot $label at epoch $epoch -> $snapshot; running fastcheck on CPU" >> "$WLOG"
        if "$PY" "$FASTCHECK" --checkpoint "$snapshot" --output "$out_json" --device cpu >> "$OUT_DIR/${TAG}_${label}.fastcheck.log" 2>&1; then
          if [ -n "$REF_TAG" ] && [ -f "$OUT_DIR/${REF_TAG}_${label}.json" ]; then
            annotate_ref "$out_json" "$OUT_DIR/${REF_TAG}_${label}.json" "$REF_TAG"
          fi
          S0=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["S0"])' "$out_json" 2>/dev/null || echo "")
          FCLOUD=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["F_cloud"])' "$out_json" 2>/dev/null || echo "")
          DELTA=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("delta_vs_ref_pp",""))' "$out_json" 2>/dev/null || echo "")
          echo "[$(date -u +%FT%TZ)] RESULT $TAG $label S0=$S0 F_cloud=$FCLOUD threshold=$threshold rule=$RULE ref=$REF_TAG delta_vs_ref=$DELTA" >> "$WLOG"
          if [ -n "$S0" ] && [ "$RULE" != "none" ]; then
            if "$PY" -c 'import sys; sys.exit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)' "$S0" "$threshold"; then
              if [ "$RULE" = "stop" ]; then
                echo "[$(date -u +%FT%TZ)] STOP RULE: S0=$S0 < $threshold at $label; killing training pid $TRAIN_PID" >> "$WLOG"
                touch "$PIPE_DIR/FASTCHECK_STOP_${TAG}"
                kill -TERM "$TRAIN_PID" 2>/dev/null || true
              else
                echo "[$(date -u +%FT%TZ)] REPORT-ONLY flag: S0=$S0 < $threshold at $label (training continues)" >> "$WLOG"
                touch "$PIPE_DIR/FASTCHECK_WARN_${TAG}_${label}"
              fi
            fi
          fi
        else
          echo "[$(date -u +%FT%TZ)] FASTCHECK FAILED for $label; see ${TAG}_${label}.fastcheck.log" >> "$WLOG"
          touch "$attempted"
          touch "$PIPE_DIR/FASTCHECK_FAILED_${TAG}_${label}"
        fi
      fi
    done
  fi
  sleep 20
done
