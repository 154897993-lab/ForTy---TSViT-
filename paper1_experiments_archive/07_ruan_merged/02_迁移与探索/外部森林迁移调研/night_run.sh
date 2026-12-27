#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>night/queue.lock
flock -n 9 || exit 1
url=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/night-frozen-v1
retry(){
 for i in 1 2 3 4;do
  if "$@";then return 0;fi
  echo "$(date -u) RETRY $i $1"
  sleep 20
 done
 return 1
}
backup(){
 tar czf night/progress.tgz night/out/*.csv night/plans/*.json night/main.log &&
 aws s3 cp night/progress.tgz "$url/progress.tgz" --only-show-errors
}
echo "$(date -u) QUEUED_AFTER_SIX"
while tmux has-session -t '=sixmain' 2>/dev/null;do sleep 10;done
if ! grep -q S3_VERIFIED six/main.log; then
 echo PREVIOUS_NEEDS_RECOVERY
 retry bash six_run.sh >>six/main.log 2>&1 || echo PREVIOUS_INCOMPLETE
fi
while tmux has-session -t '=nightdata' 2>/dev/null || tmux has-session -t '=nightplan' 2>/dev/null;do sleep 10;done
if ! grep -q REBUILT night/data.log; then
 retry .venv/bin/python -u night_fetch.py && retry .venv/bin/python -u night_rebuild.py || echo DATA_INCOMPLETE
fi
retry .venv/bin/python -u night_plan.py
(while sleep 120;do backup || echo BACKUP_RETRY;done) &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
retry .venv/bin/python -u night_eval.py
kill "$pid" 2>/dev/null || true
wait "$pid" || true
trap - EXIT
retry backup || echo PROGRESS_BACKUP_FAILED
retry .venv/bin/python -u night_report.py
echo "$(date -u) DONE"
