#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>seven/run.lock
flock -n 8 || exit 1
echo "$(date -u) QUEUED"
while tmux has-session -t '=sixmain' 2>/dev/null || tmux has-session -t '=nightmain' 2>/dev/null;do sleep 15;done
for arg in --cloud --flair;do
 .venv/bin/python -u seven_eval.py "$arg" || echo "incomplete $arg"
done
.venv/bin/python -u seven_report.py
