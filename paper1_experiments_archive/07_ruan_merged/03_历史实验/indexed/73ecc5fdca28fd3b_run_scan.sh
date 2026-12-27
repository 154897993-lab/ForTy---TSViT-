#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "$HOME/paper1-forty-v54"
trap 'status=$?; printf "SCAN_QUEUE_FAILED line=%s status=%s\n" "$LINENO" "$status"; exit "$status"' ERR
exec 9>gpu-queue.lock
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
export AWS_PAGER="" AWS_MAX_ATTEMPTS=7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
base=s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon
queue=scan-v2
partition=${1:-0}
partitions=${2:-1}
for family in DualSup CACstar; do
  for n in 13 14 15; do
    model="$family$n"
    key="$model"
    if [[ "$family" == CACstar ]]; then key="scan-v2-source/$model"; fi
    mkdir -p "$queue/weights/$model"
    if [[ ! -s "$queue/weights/$model/best.pt" ]]; then
      aws s3 cp "$base/$key/best.pt" "$queue/weights/$model/best.pt.part" --only-show-errors
      mv "$queue/weights/$model/best.pt.part" "$queue/weights/$model/best.pt"
    fi
  done
  output="$base/scan-v2-eval/$family"
  common=(--family "$family" --weights "$queue/weights" --grid "$queue/val_19661_scan45.csv"
    --output "$queue/results/$family" --s3-output "$output" --val-manifest inputs/validation_manifest.csv
    --norm-stats inputs/norm_stats.json --data-root /opt/dlami/nvme/paper1-forty-v54
    --storage tar_npz --scale-mode reflectance --skip-sha256-check --device cuda:0 --workers 3 --batch-size 4)
  if [[ "$family" == CACstar && "$partitions" -gt 1 ]]; then
    for ((part=0; part<partitions; part++)); do
      until aws s3 cp "$base/scan-v2-eval/DualSup/partition-$part.done" - --only-show-errors >/dev/null 2>&1; do sleep 45; done
    done
  fi
  echo "$(date -Is) SCAN_FAMILY_BEGIN $family partition=$partition/$partitions"
  .venv-exact/bin/python "$queue/eval_scan45.py" "${common[@]}" --smoke
  .venv-exact/bin/python "$queue/eval_scan45.py" "${common[@]}" --partition "$partition" --partitions "$partitions"
  printf '%s finished %s %s/%s\n' "$(date -Is)" "$family" "$partition" "$partitions" |
    aws s3 cp - "$output/partition-$partition.done" --only-show-errors
done
echo "$(date -Is) SCAN_QUEUE_DONE"
