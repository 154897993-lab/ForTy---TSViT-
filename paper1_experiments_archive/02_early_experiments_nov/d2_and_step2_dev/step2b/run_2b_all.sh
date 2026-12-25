#!/bin/bash
set -euo pipefail
cd /home/ubuntu/paper1-v72/step2b_ops
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
echo "START $(date -u +%FT%TZ)"
$PY -u run_2b_seed.py --seed 20261114 > driver_seed20261114.log 2>&1
echo "SEED_20261114_DONE $(date -u +%FT%TZ)"
$PY -u run_2b_seed.py --seed 20261115 > driver_seed20261115.log 2>&1
echo "SEED_20261115_DONE $(date -u +%FT%TZ)"
echo "ALL_DONE $(date -u +%FT%TZ)"
