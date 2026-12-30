#!/usr/bin/env bash
# No SSH, machine management, cloud credentials or segmentation inference here.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:-} == --selftest ]]; then
  cd "$(dirname "$0")"
  exec "${A16_PYTHON:-python3}" -B a16_seal.py --selftest
fi
R=/opt/dlami/nvme/p012_00109
id=${1:?usage: bash run_a16.sh a16_00109_YYYYMMDDTHHMMSSZ_hash}
[[ "$id" =~ ^a16_00109_[0-9]{8}T[0-9]{6}Z_[a-f0-9]{8,16}$ ]] || exit 64
mountpoint -q /opt/dlami/nvme
[[ "$(realpath "$R")" == "$R" && "$(realpath "$R/runs")" == "$R/runs" ]]
cd "$R"
export RUN_ID="$id" P012_R="$R" P012_RUN="$R/runs/$id" RUN="$R/runs/$id"
# Separate cache settings from any old run-specific env.sh.
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache" HF_HOME="$R/cache/hf" TORCH_HOME="$R/cache/torch"
export CUDA_CACHE_PATH="$R/cache/cuda" PROJ_NETWORK=OFF GDAL_CACHEMAX=256
export HF_HUB_OFFLINE=1 GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
py="$R/venv/bin/python"
[[ -x "$py" ]]
mkdir -p "$TMPDIR"
exec 9>"$R/runs/.a16.lock"
flock -n 9 || { echo "An A16 job holds the lock"; exit 75; }
if [[ -e "$RUN" ]]; then
  [[ ${2:-} == --resume && ! -L "$RUN" && ! -e "$RUN/state/STOP.json" && ! -e "$RUN/state/sealed" ]] || exit 65
else
  mkdir "$RUN"
fi
mkdir -p "$RUN"/{work,outbox,ack,state,logs}
for dir in work outbox ack state logs; do [[ ! -L "$RUN/$dir" ]]; done
export A16_SRC="$R/src"
cd "$A16_SRC"
exec >>"$RUN/logs/job.log" 2>&1
echo "A16 start $id $(date -u)"
/usr/bin/python3 -Bu spot_watch.py &
watch=$!
finish() {
  code=$?
  trap - EXIT
  kill "$watch" 2>/dev/null || true
  wait "$watch" 2>/dev/null || true
  if (( code != 0 )); then
    echo "A16 interrupted status $code"
    "$py" -B -c 'from a16_io import *; files=[p for p in [RUN/"state/STOP.json",W/"http_events.jsonl"] if p.exists()]; packet("interrupted",files)' || true
  fi
  exit "$code"
}
trap finish EXIT
sleep 6
kill -0 "$watch"
[[ ! -f "$RUN/state/STOP.json" ]]
"$py" -Bu a16_seal.py --selftest | tee "$RUN/logs/selftest.log"
"$py" -Bu a16_seal.py --init
# Require the Windows verifier to ACK the first packet before any paid COG work.
for i in {1..60}; do
  [[ ! -f "$RUN/state/STOP.json" ]]
  if cmp -s "$RUN/outbox/000001.ready" "$RUN/ack/000001"; then break; fi
  sleep 2
done
cmp -s "$RUN/outbox/000001.ready" "$RUN/ack/000001" || exit 76
stage() {
  local name=$1
  shift
  [[ ! -f "$RUN/state/STOP.json" ]]
  kill -0 "$watch"
  [[ $(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9) -gt 40 ]]
  if [[ ! -f "$RUN/state/$name.done" ]]; then
    echo "Starting $name $(date -u)"
    "$py" -Bu "$@"
    touch "$RUN/state/$name.done"
  fi
}
stage engineering a16_engineering.py
stage grid a16_grid_h4.py
stage ocm a16_ocm_6branch.py
stage bench a16_ocm_6branch.py --bench
stage seal a16_seal.py --seal
touch "$RUN/state/sealed"
echo "Remote seal ready. Verify Windows index before claiming delivery."
