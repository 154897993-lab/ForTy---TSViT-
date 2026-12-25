#!/bin/bash
set -euo pipefail
cd /home/ubuntu/paper1-v72/step2c_ops
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
echo "START $(date -u +%FT%TZ)"
for seed in 20261113 20261114 20261115; do
  $PY -u run_2c_seed.py --seed "$seed" --groups M-CAC P-CAC VF-CAC > "driver_seed${seed}.log" 2>&1
  echo "SEED_${seed}_DONE $(date -u +%FT%TZ)"
done
echo "ALL_DONE $(date -u +%FT%TZ)"
