#!/usr/bin/env bash
set -euo pipefail
umask 077
node=$1
py=$2
[[ $node == va || $node == seoul || $node == both ]]
run_workers() {
  if [[ $node != both ]]; then
    "$py" -Bu independent_grid_val.py --run "$node"
    return
  fi
  # Shared host lock and heartbeat, independent Python state and point locks.
  "$py" -Bu independent_grid_val.py --run va &
  local va_pid=$!
  "$py" -Bu independent_grid_val.py --run seoul &
  local seoul_pid=$! rc=0
  wait "$va_pid" || rc=$?
  wait "$seoul_pid" || rc=$?
  return "$rc"
}
if [[ ${3:-} == --selftest ]]; then
  # Exercise this exact dispatch and wait logic, without a watcher, network or files.
  mock_worker() { [[ $1 == -Bu && $2 == independent_grid_val.py && $3 == --run ]] || return 1; echo "$4"; }
  py=mock_worker
  run_workers
  exit
fi
export RUN="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROJ_NETWORK=OFF PYTHONDONTWRITEBYTECODE=1
exec 9>worker.lock
flock -n 9
mkdir -p state
test ! -e state/STOP.json
/usr/bin/python3 -Bu spot_watch.py &
watch=$!
trap 'kill "$watch" 2>/dev/null || true' EXIT
sleep 6
run_workers
