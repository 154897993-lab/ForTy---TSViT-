#!/usr/bin/env bash
set -euo pipefail
root=$HOME/paper1-forty-v54
store=/opt/dlami/nvme/paper1-forty-v54
s3=s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130
mkdir -p "$store"/{train,validation,manifests}
export AWS_PAGER="" AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=6
for name in train_manifest.csv validation_manifest.csv; do
  aws s3 cp "$s3/manifests/$name" "$store/manifests/$name" --only-show-errors
done
for split in validation train; do
  date -Is
  printf 'Syncing %s tars\n' "$split"
  aws s3 sync "$s3/$split/" "$store/$split/" --exclude '*' --include '*.tar' --only-show-errors
  find "$store/$split" -name '*.tar' -type f | wc -l
  touch "$root/$split.tars.ready"
done
