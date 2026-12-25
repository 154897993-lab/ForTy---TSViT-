#!/usr/bin/env bash
# Step 3 (160k) GPU-A (高辉) pipeline orchestrator — instruction v1.5.
#   A13 -> Adapter13(+T46 eval) -> CAC*13 -> A14 -> CAC*14 -> A15 -> CAC*15
# v1.5 rules:
#   * Adapter14/Adapter15 are PAUSED (never launched); Adapter13 kept as ablation.
#   * GPU-A is train-only: no CAC* final eval, no A+R_160k, no SCG; all
#     evaluations belong to 阮业诚 GPU-B (main table locked to (0.4,0.6)).
#   * A14/A15 40k/80k fastchecks record their own trajectory only; no A13/A14
#     comparison and no auto-stop (user rule 2026-12-11).
#   * CAC*14 40k/80k fastchecks vs same-seed A14 (68.098/70.124): > 1.5 pp
#     below -> stop and report (user rule 2026-12-09).
#   * CAC*15 40k/80k fastchecks vs same-seed A15 fastchecks: > 1.5 pp below
#     -> report only (v1.5), pending further user override.
#   * Mandatory: preserve each CAC* stage1 epoch_25.pt and emit
#     CACstar{13,14,15}_stage1_handoff.{json,md} for 阮业诚.
# All paths / hyperparameters are exactly those of the instruction book.
set -Eeuo pipefail

W=/home/ubuntu/paper1-v72/step3_160k_gaohui
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
SCRIPTS=$W/scripts
LOG=$W/logs
PIPE=$W/pipeline
STATUS=$PIPE/PIPELINE_STATUS.json
mkdir -p "$LOG" "$PIPE" "$PIPE/reports" "$W/fastcheck" "$W/handoff" "$W/eval" "$W/scg" "$W/train"

cd "$W"

exec 9>"$PIPE/pipeline.lock"
flock -n 9 || { echo "pipeline already running (lock held)"; exit 1; }
echo $$ > "$PIPE/driver.pid"

# log to stderr so messages never pollute $(...) command substitutions
log() { echo "[$(date -u +%FT%TZ)] $*" >&2; }

set_status() {
  local stage=$1 phase=$2 state=$3 detail=${4:-}
  "$PY" - "$STATUS" "$stage" "$phase" "$state" "$detail" <<'PY' || true
import json, os, sys
from datetime import datetime, timezone
path, stage, phase, state, detail = sys.argv[1:6]
try:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
except Exception:
    d = {}
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
d.update({"pipeline": "gaohui_step3_160k_v1_5", "stage": stage,
          "phase": phase, "state": state, "updated_utc": now})
if detail:
    d["detail"] = detail
d.setdefault("history", []).append(
    {"utc": now, "stage": stage, "phase": phase, "state": state, "detail": detail})
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(d, f, ensure_ascii=False, indent=2)
os.replace(tmp, path)
PY
}

trap 'rc=$?; log "PIPELINE ERROR rc=$rc at line ${LINENO}"; set_status "error" "unexpected" "failed" "rc=$rc line=${LINENO}"' ERR

# ---------------------------------------------------------------- preflight
preflight() {
  log "preflight: checking python / scripts / hashes / data"
  [ -x "$PY" ] || { log "missing python $PY"; return 1; }
  for f in "$W/repo/train_v72.py" "$SCRIPTS/train_adapter_160k.py" \
           "$SCRIPTS/train_anchored_160k.py" "$SCRIPTS/fastcheck_160k.py" \
           "$SCRIPTS/eval_gated_fast_2c3.py" "$SCRIPTS/eval_scg_gated_2c3.py" \
           "$SCRIPTS/eval_single_fast_2c1.py" \
           "$SCRIPTS/make_handoff_receipt.py" "$SCRIPTS/watch_fastcheck_160k.sh"; do
    [ -f "$f" ] || { log "missing script $f"; return 1; }
  done
  "$PY" - "$W/repo/cloud_haze_v2.py" "$IN/train_parent.csv" <<'PY'
import hashlib, sys
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
cloud, train = sys.argv[1], sys.argv[2]
cloud_sha = sha(cloud)
train_sha = sha(train)
assert cloud_sha == "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da", cloud_sha
assert train_sha == "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e", train_sha
rows = sum(1 for _ in open(train, "rb")) - 1
assert rows == 160191, rows
print("preflight hashes OK (cloud %s..., train %s..., rows %d)" % (cloud_sha[:12], train_sha[:12], rows))
PY
  if pgrep -af "train_v72.py|train_adapter_160k.py|train_anchored_160k.py" | grep -v -E "pgrep|run_pipeline" >/dev/null 2>&1; then
    log "another training process is already running; refusing to start"
    pgrep -af "train_v72.py|train_adapter_160k.py|train_anchored_160k.py" || true
    return 1
  fi
  log "preflight OK"
}
preflight
if [ "${1:-}" = "--preflight" ]; then echo "PREFLIGHT ONLY: OK"; exit 0; fi

# ---------------------------------------------------------------- helpers
a_training_complete() {
  local d=$1
  [ -f "$d/best.pt" ] || return 1
  [ -f "$d/run_summary.json" ] || return 1
  "$PY" - "$d/run_summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
sys.exit(0 if d.get("training_completed") is True else 1)
PY
}

adapter_complete() {
  local d=$1
  [ -f "$d/epoch_24.pt" ] && [ -f "$d/train_summary.json" ]
}

cac_ft_complete() {
  local d=$1
  [ -f "$d/epoch_5.pt" ] && [ -f "$d/ft_summary.json" ]
}

a_fullval_s0() { # $1 = train/Axx dir; prints selected last-3 full-val S0 in percent
  "$PY" - "$1/run_summary.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
sel = d.get("selected_last3_epoch")
scores = {int(x["epoch"]): float(x["s0_forest_macro_f1"]) for x in d.get("last3_select_s0_scores", [])}
if sel is None or int(sel) not in scores:
    raise SystemExit("cannot resolve selected last3 S0")
print("%.6f" % (scores[int(sel)] * 100.0))
PY
}

fastcheck_s0() { # $1 = json path; prints S0 or empty
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["S0"])' "$1" 2>/dev/null || true
}

relative_fastcheck_spec() { # $1 = ref model id, $2 = margin pp; prints per-target spec or empty
  local ref_model=$1 margin=$2
  local s40 s80 t40 t80
  s40=$(fastcheck_s0 "$W/fastcheck/${ref_model}_40k.json")
  s80=$(fastcheck_s0 "$W/fastcheck/${ref_model}_80k.json")
  if [ -n "$s40" ] && [ -n "$s80" ]; then
    t40=$("$PY" -c 'import sys; print("%.3f" % (float(sys.argv[1])-float(sys.argv[2])))' "$s40" "$margin")
    t80=$("$PY" -c 'import sys; print("%.3f" % (float(sys.argv[1])-float(sys.argv[2])))' "$s80" "$margin")
    printf '8:40k:%s,16:80k:%s\n' "$t40" "$t80"
  else
    printf '\n'
  fi
}

handoff() {
  local model=$1 ckpt=$2 notes=$3
  if [ -f "$W/handoff/${model}_handoff.json" ] && [ -f "$W/handoff/${model}_handoff.md" ]; then
    log "handoff already exists for $model; keeping existing files"
    return 0
  fi
  log "handoff: $model <- $ckpt"
  "$PY" "$SCRIPTS/make_handoff_receipt.py" --model-id "$model" --checkpoint "$ckpt" \
        --notes "$notes" >> "$LOG/handoff.log" 2>&1
}

run_training() {
  local stage=$1 outdir=$2 logfile=$3
  shift 3
  local cmd=("$@")
  mkdir -p "$outdir"
  log "=== $stage: training start ==="
  set_status "$stage" "training" "running"
  PYTHONUNBUFFERED=1 "${cmd[@]}" >> "$LOG/$logfile" 2>&1 &
  local tpid=$!
  echo "$tpid" > "$PIPE/current_train.pid"
  local rc=0
  wait "$tpid" || rc=$?
  rm -f "$PIPE/current_train.pid"
  if [ "$rc" -ne 0 ]; then
    log "=== $stage: training FAILED rc=$rc (log: logs/$logfile) ==="
    return "$rc"
  fi
  log "=== $stage: training process exited 0 ==="
}

run_watched_training() {
  local stage=$1 outdir=$2 logfile=$3 spec=$4 threshold=$5 rule=$6 ref_tag=${7:-}
  shift 7
  local cmd=("$@")
  mkdir -p "$outdir"
  log "=== $stage: training start (fastcheck spec=$spec threshold=$threshold rule=$rule ref=$ref_tag) ==="
  set_status "$stage" "training" "running"
  PYTHONUNBUFFERED=1 "${cmd[@]}" >> "$LOG/$logfile" 2>&1 &
  local tpid=$!
  echo "$tpid" > "$PIPE/current_train.pid"
  "$SCRIPTS/watch_fastcheck_160k.sh" "$outdir" "$W/fastcheck" "$stage" "$spec" \
      "$threshold" "$rule" "$tpid" "$PIPE" "$ref_tag" >> "$LOG/${stage}_fastcheck.log" 2>&1 &
  local wpid=$!
  log "fastcheck watcher pid=$wpid; training pid=$tpid"
  local rc=0
  wait "$tpid" || rc=$?
  rm -f "$PIPE/current_train.pid"
  wait "$wpid" || true
  if [ -f "$PIPE/FASTCHECK_STOP_${stage}" ]; then
    log "=== $stage: FASTCHECK STOP RULE TRIGGERED — pipeline halted ==="
    set_status "$stage" "fastcheck_stop" "stopped" "S0 below v1.5 threshold; see logs/${stage}_fastcheck.log and fastcheck/"
    exit 42
  fi
  if [ "$rc" -ne 0 ]; then
    log "=== $stage: training FAILED rc=$rc (log: logs/$logfile) ==="
    return "$rc"
  fi
  log "=== $stage: training process exited 0 ==="
}

# ---------------------------------------------------------------- stages
stage_a() {
  local stage=$1 seed=$2
  local out="$W/train/$stage"
  if a_training_complete "$out"; then
    log "$stage: already complete, skipping training"
  else
    local args=("$PY" "$W/repo/train_v72.py"
      --group A --seed "$seed" --output "$out"
      --device cuda:0 --precision float32 --base-channels 16
      --train-manifest "$IN/train_parent.csv"
      --monitor-val-manifest "$IN/val_2000.csv"
      --select-val-manifest "$IN/validation_manifest.csv"
      --norm-stats "$IN/norm_stats.json"
      --data-root "$DATA" --storage tar_npz --scale-mode reflectance --skip-sha256-check
      --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4
      --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0
      --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200)
    if [ -f "$out/last.pt" ]; then args+=(--resume); fi
    # v1.5.1 (user rule 2026-12-11): A14/A15 fastchecks record their own
    # trajectory only; do NOT compare to A13/A14 and do not auto-stop.
    local spec rule threshold ref_tag
    spec="8:40k,16:80k"; rule="none"; threshold="0"; ref_tag=""
    run_watched_training "$stage" "$out" "$stage.log" "$spec" "$threshold" "$rule" "$ref_tag" "${args[@]}"
    a_training_complete "$out" || { log "$stage: completion check FAILED (best.pt/run_summary)"; return 1; }
  fi
  handoff "$stage" "$out/best.pt" "160k A seed $seed"
  set_status "$stage" "done" "complete"
}

stage_adapter13() {
  local out="$W/train/Adapter13"
  local eval_dir="$W/eval/Adapter13_ep24"
  local scg_dir="$W/scg/Adapter13_ep24"
  if adapter_complete "$out"; then
    log "Adapter13: already complete, skipping training"
  else
    local args=("$PY" "$SCRIPTS/train_adapter_160k.py"
      --a-checkpoint "$W/train/A13/best.pt"
      --output "$out"
      --mode multiscale_plus --seed 20261113
      --epochs 24 --lr 1e-4 --lr-min 1e-5 --beta 1.0 --lam 1.0
      --batch-size 32 --workers 4 --grad-clip 10.0 --device cuda:0
      --save-epochs 24 --log-every 200)
    if [ -f "$out/last.pt" ]; then args+=(--resume); fi
    run_training "Adapter13" "$out" "Adapter13.log" "${args[@]}"
    adapter_complete "$out" || { log "Adapter13: completion check FAILED (epoch_24/train_summary)"; return 1; }
  fi

  if [ ! -f "$eval_dir/eval_summary.json" ]; then
    log "Adapter13: T46 full val_19661 eval (S0+S1-S3, gated)"
    set_status "Adapter13" "eval_val19661" "running"
    "$PY" "$SCRIPTS/eval_gated_fast_2c3.py" --checkpoint "$out/epoch_24.pt" \
          --output "$eval_dir" >> "$LOG/Adapter13_eval.log" 2>&1
  else
    log "Adapter13: eval_summary.json already present, skipping S0+S1-S3 eval"
  fi
  if [ ! -f "$scg_dir/scg_interface_check.json" ]; then
    log "Adapter13: T46 SCG eval (4,989 blocks)"
    set_status "Adapter13" "eval_scg" "running"
    "$PY" "$SCRIPTS/eval_scg_gated_2c3.py" --checkpoint "$out/epoch_24.pt" \
          --output "$scg_dir" >> "$LOG/Adapter13_scg.log" 2>&1
  else
    log "Adapter13: scg_interface_check.json already present, skipping SCG eval"
  fi

  local a13_s0
  a13_s0=$(a_fullval_s0 "$W/train/A13") || { log "Adapter13: cannot read A13 full-val S0"; return 1; }
  "$PY" - "$eval_dir/eval_summary.json" "$scg_dir/scg_interface_check.json" \
      "$PIPE/reports/Adapter13_gate.json" "$a13_s0" <<'PY'
import json, sys
from datetime import datetime, timezone
es = json.load(open(sys.argv[1], encoding="utf-8"))
sc = json.load(open(sys.argv[2], encoding="utf-8"))
a13 = float(sys.argv[4])
s0 = round(es["forest_macro_f1_by_scene"]["S0"] * 100.0, 3)
fc = round(es["F_cloud"] * 100.0, 3)
scg = round(sc["mean_forest_macro_f1_across_cloud_seeds"] * 100.0, 3)
a13r = round(a13, 3)
delta = round(s0 - a13r, 3)
gates = {
    "delta_S0_vs_A13_ge_-0.10_pp": delta >= -0.10,
    "F_cloud_ge_58.5": fc >= 58.5,
    "SCG_ge_52.0": scg >= 52.0,
}
out = {
    "model": "Adapter13", "protocol": "step3_160k_track1_first_eval_v1.1",
    "split": "validation", "official_test_accessed": False,
    "S0": s0, "A13_S0": a13r, "delta_S0_pp": delta,
    "F_cloud": fc, "SCG": scg,
    "gates": gates, "PASS_ALL": all(gates.values()),
    "F_cloud_extra_gate_pending": "F_cloud >= A+R_160k + 1.5 pp (A+R_160k not yet available)",
    "eval_summary": sys.argv[1], "scg_check": sys.argv[2],
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
PY
  set_status "Adapter13" "done" "complete" "gate report: $PIPE/reports/Adapter13_gate.json"
  handoff "Adapter13" "$out/epoch_24.pt" "160k Track1 M2_plus seed 20261113 fixed epoch 24; v1.1 T46 gate report pipeline/reports/Adapter13_gate.json"
}

stage_cac() {
  local n=$1 seed=$2 anchor_ckpt=$3 a_model=$4
  local s1="$W/train/CACstar${n}_stage1"
  local s2="$W/train/CACstar${n}_ft"

  if a_training_complete "$s1"; then
    log "CACstar${n}_stage1: already complete, skipping training"
  else
    # v1.5.1 (user rule 2026-12-09): each CAC* fastcheck references its own
    # same-seed A fastcheck (A14: 68.098/70.124; A15 read dynamically).
    # CAC*14: >1.5 pp below A14 -> stop and report; CAC*15: report only.
    local spec rule threshold ref_tag
    ref_tag="$a_model"
    spec=$(relative_fastcheck_spec "$a_model" 1.5)
    case "$n" in
      13|14) rule="stop" ;;
      *)     rule="report" ;;
    esac
    if [ -n "$spec" ]; then
      threshold="0"
    else
      spec="8:40k,16:80k"; rule="none"; threshold="0"
      log "WARN: ${a_model} 40k/80k fastcheck JSONs missing; CACstar${n} fastcheck rule disabled"
    fi
    local args=("$PY" "$W/repo/train_v72.py"
      --group CAC --seed "$seed" --output "$s1"
      --device cuda:0 --precision float32 --base-channels 16
      --train-manifest "$IN/train_parent.csv"
      --monitor-val-manifest "$IN/val_2000.csv"
      --select-val-manifest "$IN/validation_manifest.csv"
      --norm-stats "$IN/norm_stats.json"
      --data-root "$DATA" --storage tar_npz --scale-mode reflectance --skip-sha256-check
      --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4
      --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0
      --kl-warmup-epochs 2.0 --kl-warmup-mode epoch
      --clean-bn --cloud-ce-weight 0.2 --kl-weight 1.0 --log-every 200)
    if [ -f "$s1/last.pt" ]; then args+=(--resume); fi
    run_watched_training "CACstar${n}_stage1" "$s1" "CACstar${n}_stage1.log" \
        "$spec" "$threshold" "$rule" "$ref_tag" "${args[@]}"
    a_training_complete "$s1" || { log "CACstar${n}_stage1: completion check FAILED"; return 1; }
  fi

  # v1.5/v1.6 mandatory: preserve stage1 epoch_25 and best separately.
  for f in "$s1/epoch_25.pt" "$s1/best.pt"; do
    if [ ! -f "$f" ]; then
      log "ERROR: CACstar${n}_stage1 required file missing: $f"
      return 1
    fi
  done
  if [ "$n" = "15" ]; then
    # v1.6 requires two separately named stage1 handoffs for seed 15.
    handoff "CACstar15_stage1_ep25" "$s1/epoch_25.pt" \
        "160k CAC*15 stage1 epoch 25 seed $seed (stage2 init; v1.6 mandatory handoff for 阮业诚 GPU-B)"
    handoff "CACstar15_stage1_best" "$s1/best.pt" \
        "160k CAC*15 stage1 selected best.pt seed $seed (v1.6 mandatory handoff for 阮业诚 GPU-B)"
  fi
  handoff "CACstar${n}_stage1" "$s1/epoch_25.pt" \
      "160k CAC* stage1 epoch 25 seed $seed (stage2 init; v1.5/v1.6 handoff for 阮业诚 GPU-B)"

  # v1.6 hard gate: CAC*15 stage2 anchor MUST be A15/best.pt (ep23, sha aa2c6d74...).
  if [ "$n" = "15" ]; then
    log "CACstar15: verifying anchor $anchor_ckpt (must be A15/best.pt ep23 sha aa2c6d74...)"
    if ! "$PY" - "$anchor_ckpt" <<'PY'
import hashlib, sys, torch
p = sys.argv[1]
c = torch.load(p, map_location="cpu", weights_only=True)
sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
epoch = int(c.get("epoch", -1))
assert p.endswith("/train/A15/best.pt"), p
assert sha.startswith("aa2c6d74"), sha
assert epoch == 23, epoch
print("A15 anchor OK: epoch=%d sha=%s" % (epoch, sha))
PY
    then
      log "ERROR: CACstar15 anchor verification FAILED; refusing to start FT"
      return 1
    fi
  fi

  if cac_ft_complete "$s2"; then
    log "CACstar${n}_ft: already complete, skipping 5-epoch anchored FT"
  else
    local args2=("$PY" "$SCRIPTS/train_anchored_160k.py"
      --init-ckpt "$s1/best.pt"
      --anchor-ckpt "$anchor_ckpt"
      --output "$s2"
      --seed "$seed" --epochs 5 --lr 5e-5 --lr-min 1e-5
      --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0
      --batch-size 32 --workers 4 --device cuda:0 --log-every 200)
    if [ -f "$s2/last.pt" ]; then args2+=(--resume); fi
    run_training "CACstar${n}_ft" "$s2" "CACstar${n}_ft.log" "${args2[@]}"
    cac_ft_complete "$s2" || { log "CACstar${n}_ft: completion check FAILED"; return 1; }
  fi

  # v1.5/v1.6: no full eval / SCG during training; finals go to 阮业诚 GPU-B.
  if [ "$n" = "15" ]; then
    "$PY" - "$PIPE/reports/CACstar15_summary.json" "$s1/epoch_25.pt" "$s1/best.pt" "$s2/epoch_5.pt" <<'PY'
import hashlib, json, os, sys
from datetime import datetime, timezone
out = {"model": "CACstar15", "seed": 20261115,
       "split": "validation", "official_test_accessed": False}
for key, p in (("stage1_epoch25", sys.argv[2]),
               ("stage1_best", sys.argv[3]),
               ("stage2_epoch5", sys.argv[4])):
    out[key] = {"path": p, "bytes": os.path.getsize(p),
                "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
out["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
PY
    local sha_s1e25 sha_s1best sha_s2e5
    sha_s1e25=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage1_epoch25"]["sha256"])' "$PIPE/reports/CACstar15_summary.json")
    sha_s1best=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage1_best"]["sha256"])' "$PIPE/reports/CACstar15_summary.json")
    sha_s2e5=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage2_epoch5"]["sha256"])' "$PIPE/reports/CACstar15_summary.json")
    handoff "CACstar15" "$s2/epoch_5.pt" \
        "160k CAC*15 locked 2C-2 recipe fixed epoch 5 (seed $seed); v1.6 three SHAs: stage1_epoch25=$sha_s1e25 stage1_best=$sha_s1best stage2_epoch5=$sha_s2e5; evaluations by 阮业诚 GPU-B"
  else
    handoff "CACstar${n}" "$s2/epoch_5.pt" \
        "160k CAC* locked 2C-2 recipe fixed epoch 5 (seed $seed); v1.5: all evaluations by 阮业诚 GPU-B"
  fi
  set_status "CACstar${n}" "done" "complete"
}

# ---------------------------------------------------------------- main
main() {
  log "==================== PIPELINE START v1.5 (高辉 GPU-A 160k, train-only) ===================="
  set_status "setup" "start" "running"
  stage_a "A13" 20261113
  stage_adapter13
  stage_cac 13 20261113 "$W/train/A13/best.pt" "A13"
  stage_a "A14" 20261114
  stage_cac 14 20261114 "$W/train/A14/best.pt" "A14"
  stage_a "A15" 20261115
  stage_cac 15 20261115 "$W/train/A15/best.pt" "A15"
  touch "$PIPE/PIPELINE_COMPLETE"
  set_status "done" "mainline" "complete"
  log "==================== PIPELINE COMPLETE (A13/Adapter13 + CAC*13/14/15 + A14/15; evals by 阮 GPU-B) ===================="
  log "v1.5: Adapter14/15 remain paused; test_20148 remains sealed."
}

main "$@"
