#!/bin/bash
# Step 2C-3 Track 1 expansion on the Spot L4: M2_plus seed 20261115,
# 24 epochs, fixed epoch_24.pt, then S0-S3 evaluation and SCG.
# Spot anti-loss rule: back up train/ to the A10G every 3 minutes.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2b_seed20261115/train/A/best.pt
OUT=$WORK/train/M2_plus_seed20261115
EVAL=$WORK/eval/M2_plus_seed20261115_ep24
SCG=$WORK/scg/M2_plus_seed20261115_ep24
LOG=$WORK/logs
DEST=ubuntu@184.73.81.241:/home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup
SSH_KEY=$HOME/.ssh/id_ed25519_sync
SSH_CMD="ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"
mkdir -p "$OUT" "$EVAL" "$SCG" "$LOG"
$SSH_CMD ubuntu@184.73.81.241 "mkdir -p /home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/train /home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/eval /home/ubuntu/paper1-v72/step2c_v73_2c3/spot_backup/scg" || true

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
echo "[seed15-m2plus] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode multiscale_plus --seed 20261115 \
  --epochs 24 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 --save-epochs 24 \
  >> "$LOG/train_M2plus_seed20261115.log" 2>&1
touch "$OUT/TRAIN_DONE"
rsync -a -e "$SSH_CMD" "$WORK/train/" "$DEST/train/" || true
echo "[seed15-m2plus] train done $(date -u +%FT%TZ); eval start"
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_24.pt" --output "$EVAL" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_M2plus_seed20261115.log" 2>&1
touch "$EVAL/EVAL_DONE"
echo "[seed15-m2plus] eval done $(date -u +%FT%TZ); SCG start"
"$PY" -I "$WORK/scripts/eval_scg_gated_2c3.py" \
  --checkpoint "$OUT/epoch_24.pt" --output "$SCG" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/scg_M2plus_seed20261115.log" 2>&1
touch "$SCG/SCG_DONE"
kill $BK 2>/dev/null || true
rsync -a -e "$SSH_CMD" "$WORK/eval/" "$DEST/eval/" || true
rsync -a -e "$SSH_CMD" "$WORK/scg/" "$DEST/scg/" || true
echo "[seed15-m2plus] all done and synced $(date -u +%FT%TZ)"
