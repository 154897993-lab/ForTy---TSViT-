#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "$HOME/pastis-g4-official-20261215"
export PYTHONUNBUFFERED=1 AWS_PAGER="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python="$HOME/paper1-forty-v54/.venv-exact/bin/python"
prefix=s3://paper1-forty-20261125-7a4c/pastis/g4-folds2-5-20261215
trap 'rc=$?; echo "$(date -Is) TABLE4_FAILED line=$LINENO code=$rc"; exit "$rc"' ERR

expected=$(for fold in 2 3 4 5; do
  for group in DualSup CACstar; do printf 'fold%s/%s/receipt.json\n' "$fold" "$group"; done
done)
while :; do
  if listing=$(aws s3 ls "$prefix/" --recursive); then
    ready=$(awk '$4 ~ /\/fold[2-5]\/(DualSup|CACstar)\/receipt\.json$/ {sub(/^.*\/g4-folds2-5-20261215\//, "", $4); print $4}' <<< "$listing" | sort -u)
    if [[ "$ready" == "$(sort <<< "$expected")" ]]; then break; fi
  fi
  sleep 30
done
echo "$(date -Is) All eight G4 receipts located"

exec 9>"$HOME/.pastis-gpu.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$python" pastis_g4_official.py \
  --metadata "$HOME/pastis/stage0/metadata" \
  --sealed /opt/dlami/nvme/pastis-stage0-v54 \
  --cache "$HOME/pastis/stage0/cache" \
  --utae "$HOME/pastis/utae-src" --output results

"$python" - <<'PY'
import hashlib
import zipfile
from pathlib import Path

root = Path("results")
files = sorted(path for path in root.rglob("*") if path.suffix in (".json", ".csv"))
assert len(list(root.glob("Fold*/test_result.json"))) == 10
assert len(list(root.glob("Table4_*.csv"))) == 4
target = Path("PASTIS_Table4_official.zip")
tmp = target.with_suffix(".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, path.relative_to(root).as_posix())
    manifest = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n" for path in files)
    archive.writestr("SHA256SUMS.txt", manifest)
with zipfile.ZipFile(tmp) as archive:
    assert archive.testzip() is None
tmp.replace(target)
PY

artifact=PASTIS_Table4_official.zip
uri="s3://paper1-forty-20261125-7a4c/pastis/g4-official-20261215/$artifact"
aws s3 cp "$artifact" "$uri" --only-show-errors --checksum-algorithm SHA256
local_sha=$(sha256sum "$artifact" | cut -d ' ' -f1)
remote_sha=$(aws s3 cp "$uri" - --only-show-errors | sha256sum | cut -d ' ' -f1)
test "$local_sha" = "$remote_sha"
printf '%s  %s\n' "$local_sha" "$uri" > archive_s3_receipt.txt
echo "$(date -Is) TABLE4_S3_VERIFIED $local_sha"
