#!/usr/bin/env bash
set -euo pipefail
root=/home/ubuntu/paper1-v72-handoff
work=$root/step1-evidence
repo=$root/repo
scratch=/opt/dlami/nvme/paper1-v72-step1
python=$scratch/chong-paper1/bin/python
stage=$scratch/data_npz
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
status() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$work/status.log"
}
trap 'rc=$?; status "EXIT_CODE=$rc"' EXIT
cd "$repo"
status WAIT_ENV
for _ in $(seq 1 180); do
    [ ! -s "$work/env_ready.utc" ] || break
    kill -0 "$(cat "$work/setup.pid")" 2>/dev/null || break
    sleep 2
done
test -s "$work/env_ready.utc"
"$python" - <<'PY' > "$work/runtime.json"
import json, platform, torch, numpy, boto3
x=torch.ones(8,device="cuda:0")
torch.cuda.synchronize()
assert float(x.sum()) == 8 and torch.cuda.device_count() == 1
print(json.dumps({"python":platform.python_version(), "torch":torch.__version__,
    "cuda_version":torch.version.cuda,"numpy":numpy.__version__, "boto3":boto3.__version__,
    "gpu":torch.cuda.get_device_name(0),"gpu_memory_bytes":torch.cuda.get_device_properties(0).total_memory}, indent=2))
PY
mountpoint -q /opt/dlami/nvme
mkdir -p "$stage"
for split in train val; do
    if [ "$split" = train ]; then manifest=train_3k_DRAFT.csv; else manifest=val_2000_DRAFT.csv; fi
    status "STAGE_$split"
    PYTHONPATH="$repo" "$python" "$work/stage_with_timing.py" "$work/stage_"$split"_timing.json" \
        --manifest "$root/data/$manifest" --s3-bucket paper1-forty-20261125-7a4c \
        --out-dir "$stage" --workers 16 > "$work/stage_$split.log" 2>&1
done
test "$(find "$stage/train" -maxdepth 1 -type f -name '*.npz' | wc -l)" -eq 3000
test "$(find "$stage/validation" -maxdepth 1 -type f -name '*.npz' | wc -l)" -eq 2000
status STAGE_VERIFIED_3000_2000
for group in DualSup CAC; do
    dest=$work/$group
    mkdir -p "$dest"
    test ! -e "$dest/run_summary.json"
    cmd=("$python" train_v72.py --group "$group" --device cuda:0 --seed 20261113
      --precision float32 --batch-size 32 --eval-batch-size 32 --workers 4 --max-steps 200
      --train-manifest "$root/data/train_3k_DRAFT.csv" --val-manifest "$root/data/val_2000_DRAFT.csv"
      --norm-stats "$root/data/norm_stats_train160k_staging.json" --data-root "$stage"
      --storage npz --scale-mode reflectance --skip-sha256-check --output "$dest" --log-every 10)
    printf '%q ' "${cmd[@]}" > "$dest/command.sh"
    printf '\n' >> "$dest/command.sh"
    status "START_$group"
    "${cmd[@]}" > "$dest/train.log" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$dest/pid"
    date -u +%FT%TZ > "$dest/started.utc"
    wait "$pid"
    date -u +%FT%TZ > "$dest/finished.utc"
    "$python" - "$dest/run_summary.json" "$group" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
assert s["group"] == sys.argv[2] and s["steps_completed"] == 200
assert s["git_commit"] == "39dbfc0"
assert s["device"] == "cuda:0" and s["purpose"] == "research" and s["batch_size"] == 32
assert s["train_manifest_sha256"] == "9437e1beb63c43dfca599f990c7ddb2e6552e862bf96cbba77ddf463668513b1"
assert s["val_manifest_sha256"] == "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8"
assert s["norm_stats_sha256"] == "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
assert s["cloud_haze_v2_sha256"] == "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
assert s["peak_vram_allocated_mb"] > 0
PY
    status "VERIFIED_$group"
done
status COMPLETE
