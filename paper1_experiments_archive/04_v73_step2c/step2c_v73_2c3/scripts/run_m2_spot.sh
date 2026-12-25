#!/bin/bash
# Step 2C-3 M2 on the Spot L4: multiscale adapter, seed 20261113.
# Spot anti-loss rule: rsync train/ back to the A10G every 3 minutes.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
OUT=$WORK/train/M2_multiscale_seed20261113
EVAL=$WORK/eval/M2_multiscale_seed20261113_ep12
LOG=$WORK/logs
DEST=ubuntu@184.73.81.241:/home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup
SSH_KEY=$HOME/.ssh/id_ed25519_sync
SSH_CMD="ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"
mkdir -p "$OUT" "$EVAL" "$LOG"
$SSH_CMD ubuntu@184.73.81.241 "mkdir -p /home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/train /home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/eval" || true

backup_loop() {
  while true; do
    rsync -a -e "$SSH_CMD" "$WORK/train/" "$DEST/train/" || true
    sleep 180
  done
}
backup_loop &
BK=$!
trap 'kill $BK 2>/dev/null || true' EXIT

cd "$WORK"
echo "[runner-m2] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode multiscale --seed 20261113 \
  --epochs 12 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 \
  >> "$LOG/train_M2_seed20261113.log" 2>&1
touch "$OUT/TRAIN_DONE"
rsync -a -e "$SSH_CMD" "$WORK/train/" "$DEST/train/" || true
echo "[runner-m2] train done $(date -u +%FT%TZ); eval start"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$EVAL" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_M2_seed20261113.log" 2>&1
touch "$EVAL/EVAL_DONE"
kill $BK 2>/dev/null || true
rsync -a -e "$SSH_CMD" "$WORK/eval/" "$DEST/eval/" || true
echo "[runner-m2] eval done and synced $(date -u +%FT%TZ)"
