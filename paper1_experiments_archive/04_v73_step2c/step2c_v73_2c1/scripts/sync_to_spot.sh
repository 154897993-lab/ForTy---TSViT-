#!/usr/bin/env bash
set -euo pipefail
KEY=/home/ubuntu/.ssh/id_ed25519_sync
DST=ubuntu@44.222.246.86
SSH_CMD="ssh -i $KEY -o StrictHostKeyChecking=no"

$SSH_CMD $DST "mkdir -p /opt/dlami/nvme/paper1-v72-step1 /opt/dlami/nvme/paper1-v72-step2a /home/ubuntu/paper1-v72/step2a_seed20261113 /home/ubuntu/paper1-v72/step2c_v73_2c1/{logs,train,eval}"

echo "[$(date -u +%FT%TZ)] syncing inputs, repo, scripts..."
nice -n 19 ionice -c 3 rsync -a -e "$SSH_CMD" /home/ubuntu/paper1-v72/step2a_seed20261113/inputs $DST:/home/ubuntu/paper1-v72/step2a_seed20261113/
nice -n 19 ionice -c 3 rsync -a -e "$SSH_CMD" /home/ubuntu/paper1-v72/step2c_v73_2c1/repo /home/ubuntu/paper1-v72/step2c_v73_2c1/scripts $DST:/home/ubuntu/paper1-v72/step2c_v73_2c1/

echo "[$(date -u +%FT%TZ)] syncing chong-paper1 env (6GB)..."
nice -n 19 ionice -c 3 rsync -a -e "$SSH_CMD" /opt/dlami/nvme/paper1-v72-step1/chong-paper1 $DST:/opt/dlami/nvme/paper1-v72-step1/

echo "[$(date -u +%FT%TZ)] syncing data_npz (44GB)..."
nice -n 19 ionice -c 3 rsync -a -e "$SSH_CMD" /opt/dlami/nvme/paper1-v72-step2a/data_npz $DST:/opt/dlami/nvme/paper1-v72-step2a/

echo "[$(date -u +%FT%TZ)] ALL_SYNC_DONE"
