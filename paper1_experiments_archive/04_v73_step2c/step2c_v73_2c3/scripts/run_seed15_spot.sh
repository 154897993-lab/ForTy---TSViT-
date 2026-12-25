#!/bin/bash
# Step 2C-3 seed 20261115 on the Spot L4 (train -> eval -> SCG) with 3-min backups.
# usage: run_seed15_spot.sh <bottleneck|multiscale> [gate_threshold]
set -euo pipefail
MODE=${1:?usage: run_seed15_spot.sh <bottleneck|multiscale> [gate_threshold]}
TAU=${2:-0}
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
A=/home/ubuntu/paper1-v72/step2b_seed20261115/train/A/best.pt
OUT=$WORK/train/seed20261115_${MODE}
EVAL=$WORK/eval/seed20261115_${MODE}_ep12
SCG=$WORK/scg/seed20261115_${MODE}_ep12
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
echo "[seed15] start mode=$MODE tau=$TAU $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/train_gated_adapter_2c3.py" \
  --a-checkpoint "$A" --output "$OUT" --mode "$MODE" --seed 20261115 \
  --epochs 12 --beta 1.0 --lam 1.0 --lr 1e-4 --lr-min 1e-5 \
  --batch-size 32 --workers 4 --device cuda:0 \
  >> "$LOG/train_seed20261115_${MODE}.log" 2>&1
touch "$OUT/TRAIN_DONE"
rsync -a -e "$SSH_CMD" "$WORK/train/" "$DEST/train/" || true
"$PY" -I "$WORK/scripts/eval_gated_fast_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$EVAL" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_seed20261115_${MODE}.log" 2>&1
touch "$EVAL/EVAL_DONE"
"$PY" -I "$WORK/scripts/eval_scg_gated_2c3.py" \
  --checkpoint "$OUT/epoch_12.pt" --output "$SCG" --gate-threshold "$TAU" \
  --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/scg_seed20261115_${MODE}.log" 2>&1
touch "$SCG/SCG_DONE"
kill $BK 2>/dev/null || true
rsync -a -e "$SSH_CMD" "$WORK/eval/" "$DEST/eval/" || true
rsync -a -e "$SSH_CMD" "$WORK/scg/" "$DEST/scg/" || true
echo "[seed15] all done and synced $(date -u +%FT%TZ)"
