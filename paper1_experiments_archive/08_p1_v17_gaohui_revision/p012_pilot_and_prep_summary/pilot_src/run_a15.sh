#!/usr/bin/env bash
set -uo pipefail
export P012_R=/opt/dlami/nvme/p012_00109
export RUN_ID=a15_00109_20261229T1430Z_e8392f4c435d
export P012_RUN=/opt/dlami/nvme/p012_00109/runs/$RUN_ID
source /opt/dlami/nvme/p012_00109/env.sh
cd /opt/dlami/nvme/p012_00109
cmd="$1"; shift
if [ "$cmd" = "driver" ]; then
  /opt/dlami/nvme/venv/bin/python /opt/dlami/nvme/p012_00109/src/driver.py "$@" > "$P012_RUN/logs/driver_${1:-cmd}.log" 2>&1
  code=$?
  echo "DRIVER_EXIT=$code CMD=${1:-}"
  tail -30 "$P012_RUN/logs/driver_${1:-cmd}.log"
else
  script="$1"; shift
  /opt/dlami/nvme/venv/bin/python -u "/opt/dlami/nvme/p012_00109/src/$script" "$@" > "$P012_RUN/logs/${script%.py}.log" 2>&1
  code=$?
  echo "SCRIPT_EXIT=$code SCRIPT=$script"
  tail -40 "$P012_RUN/logs/${script%.py}.log"
fi
exit $code

