#!/bin/bash
set -euo pipefail
V=/opt/dlami/nvme/p012_stageB_prep/a2_00109_va
cd "$V"
PY=/opt/dlami/nvme/p012_venv/bin/python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PROJ_NETWORK=OFF
export PYTHONDONTWRITEBYTECODE=1
exec "$PY" -u -B a2_runner.py "$@"
