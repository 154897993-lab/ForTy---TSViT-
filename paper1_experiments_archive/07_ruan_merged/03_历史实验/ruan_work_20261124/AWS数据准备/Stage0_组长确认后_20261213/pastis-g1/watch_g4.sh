#!/usr/bin/env bash
set -euo pipefail

fold=$1
case "$fold" in
  2|3|4|5) ;;
  *) exit 2 ;;
esac
cd "$HOME/pastis-g4-folds2-5-20261215-fold$fold"
session="pastis-g4-fold$fold"
exec 8>watch.lock
flock -n 8

for attempt in 1 2 3; do
  while tmux has-session -t "=$session" 2>/dev/null; do
    sleep 20
  done
  if grep -qx "G4_FOLD_COMPLETE $fold" run.log; then
    echo "$(date -Is) Fold $fold complete"
    exit 0
  fi
  if ! tail -n 35 run.log | grep -iqE 'timed out|connection (reset|aborted|closed)|temporarily unavailable|SlowDown|ServiceUnavailable|HTTP (429|500|502|503|504)|Could not connect to the endpoint URL|ReadTimeout|RemoteDisconnected'; then
    echo "$(date -Is) Fold $fold stopped; inspect run.log and stage.log"
    exit 1
  fi
  if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "$(date -Is) Fold $fold stopped; GPU is occupied"
    exit 1
  fi
  echo "$(date -Is) Fold $fold transient failure; retry $attempt"
  tmux new-session -d -s "$session" 'bash run.sh >>run.log 2>&1'
done

while tmux has-session -t "=$session" 2>/dev/null; do
  sleep 20
done
grep -qx "G4_FOLD_COMPLETE $fold" run.log
