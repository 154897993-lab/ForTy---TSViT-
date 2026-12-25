#!/bin/bash
# Step 2C-3 Track 2 on the Spot L4: M2 gate + single-expert hard routing.
# Zero training.  S0/S1-S3 at tau=0.5, then SCG at tau=0.5.
# Spot anti-loss rule: rsync partial eval/scg outputs to the A10G every 3 min.
set -euo pipefail
WORK=/home/ubuntu/paper1-v72/step2c_v73_2c3
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
GATE=$WORK/train/M2_multiscale_seed20261113/epoch_12.pt
A=/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt
CAC=/home/ubuntu/paper1-v72/step2c_v73_2c1/train/Step2_FT_fromA02_a01_g05_mu0_5ep_seed20261113/epoch_5.pt
OUT=$WORK/eval/Track2_M2Gate_A_CACstar_tau05_seed20261113
SCG=$WORK/scg/Track2_M2Gate_A_CACstar_tau05_seed20261113
LOG=$WORK/logs
DEST=ubuntu@184.73.81.241:/home/ubuntu/paper1-v72/step2c_v73_2c3
SSH_KEY=$HOME/.ssh/id_ed25519_sync
SSH_CMD="ssh -i $SSH_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"
mkdir -p "$OUT" "$SCG" "$LOG"
$SSH_CMD ubuntu@184.73.81.241 "mkdir -p /home/ubuntu/paper1-v72/step2c_v73_2c3/eval /home/ubuntu/paper1-v72/step2c_v73_2c3/scg" || true

backup_loop() {
  while true; do
    rsync -a -e "$SSH_CMD" "$OUT" "$DEST/eval/" || true
    rsync -a -e "$SSH_CMD" "$SCG" "$DEST/scg/" || true
    sleep 180
  done
}
backup_loop &
BK=$!
trap 'kill $BK 2>/dev/null || true' EXIT

cd "$WORK"
echo "[track2] start $(date -u +%FT%TZ)"
"$PY" -I "$WORK/scripts/eval_track2_routed_2c3.py" \
  --gate-checkpoint "$GATE" --expert-a "$A" --expert-cac "$CAC" \
  --output "$OUT" --tau 0.5 --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_track2_routed_seed20261113.log" 2>&1
touch "$OUT/EVAL_DONE"
echo "[track2] S0-S3 done $(date -u +%FT%TZ); SCG start"
"$PY" -I "$WORK/scripts/eval_scg_routed_2c3.py" \
  --gate-checkpoint "$GATE" --expert-a "$A" --expert-cac "$CAC" \
  --output "$SCG" --tau 0.5 --batch-size 8 --workers 4 --device cuda:0 \
  >> "$LOG/eval_track2_scg_seed20261113.log" 2>&1
touch "$SCG/SCG_DONE"
kill $BK 2>/dev/null || true
rsync -a -e "$SSH_CMD" "$OUT" "$DEST/eval/" || true
rsync -a -e "$SSH_CMD" "$SCG" "$DEST/scg/" || true
echo "[track2] done and synced $(date -u +%FT%TZ)"
