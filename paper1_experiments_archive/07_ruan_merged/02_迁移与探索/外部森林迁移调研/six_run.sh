set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p six/out
url=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/six-frozen-v1
backup(){
 tar czf six/progress.tgz six/out six_*.py six_run.sh six_meta.gz six_index.csv
 aws s3 cp six/progress.tgz "$url/progress.tgz" --only-show-errors
}
(while sleep 90;do backup || echo RETRY_BACKUP;done) &
watch=$!
trap 'kill "$watch" 2>/dev/null || true' EXIT
for i in 1 2 3 4;do
 if .venv/bin/python -u six_eval.py;then
  backup
  .venv/bin/python -u six_report.py
  exit 0
 fi
 sleep 15
done
exit 1
