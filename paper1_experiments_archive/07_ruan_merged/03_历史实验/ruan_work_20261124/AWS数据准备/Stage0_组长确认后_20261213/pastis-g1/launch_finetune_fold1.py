"""Stage a light Fold 1 continuation on the existing Virginia A10G."""

import subprocess
from pathlib import Path

import launch_g4 as shared


RUN = "pastis-cac-finetune-fold1-20261216"
KEY = Path.home() / ".ssh/paper1-v72-east-forest-key.pem"
KNOWN = Path.home() / ".ssh/paper1-ondemand-0ca0077-known_hosts"
SSH = [
    "ssh", "-F", "NUL", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
    "-o", f"UserKnownHostsFile={KNOWN}", "-o", "ConnectTimeout=8", "-i", str(KEY),
    "ubuntu@100.58.105.27",
]

REMOTE = r"""#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "RUN_FAILED line=$LINENO status=$?"' ERR
umask 077
export AWS_PAGER="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
s3=s3://paper1-forty-20261125-7a4c/pastis
prefix="$s3/cac-finetune-fold1-20261216"
initial=frozen_epoch87.pt
checksum=f98947b218d82a167f529583897ed63af6d03ed330ca35163e0154bb9a8edb4c
if [[ ! -s "$initial" ]]; then
  aws s3 cp "$s3/g3-fold1-20261214-spot-06209e35/CACstar/best.pt" "$initial.part" --only-show-errors
  printf '%s  %s\n' "$checksum" "$initial.part" | sha256sum -c -
  mv "$initial.part" "$initial"
fi
printf '%s  %s\n' "$checksum" "$initial" | sha256sum -c -
printf 'fold1 finetune\n' > s3_probe.txt
aws s3 cp s3_probe.txt "$prefix/s3_probe.txt" --only-show-errors
aws s3 cp "$prefix/s3_probe.txt" - --only-show-errors | cmp - s3_probe.txt
echo S3_READ_WRITE_VERIFIED

if [[ -x .venv/bin/python ]]; then
  py=.venv/bin/python
else
  python3 -m venv .venv
  py=.venv/bin/python
fi
if ! "$py" -c 'import boto3' >/dev/null 2>&1; then
  "$py" -m pip install --disable-pip-version-check boto3 > pip-stage.log 2>&1
fi
"$py" stage_g4.py 1 /opt/dlami/nvme/pastis-cac-finetune-fold1/cache "$HOME/pastis/stage0/cache" > stage.log 2>&1 &
stage_pid=$!
if [[ ! -d utae/.git ]]; then
  git clone --quiet https://github.com/VSainteuf/utae-paps.git utae
fi
git -C utae checkout --quiet 987874e27a98bb399277f2d55eb010744d26f881
if ! "$py" -c 'import torch, numpy; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  "$py" -m pip install --disable-pip-version-check numpy > pip-train.log 2>&1
  if ! "$py" -m pip install --disable-pip-version-check torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126 >> pip-train.log 2>&1; then
    "$py" -m pip install --disable-pip-version-check torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 >> pip-train.log 2>&1
  fi
fi
"$py" -c 'import torch; assert torch.cuda.is_available(); print("CUDA_READY", torch.__version__)'
wait "$stage_pid"
tail -n 1 stage.log
if [[ ! -s output/result.json ]]; then
  "$py" finetune_fold1.py --stage0 "$PWD" --utae "$PWD/utae" --initial "$initial" --output output
fi
(
  cd output
  for name in finetuned.pt result.json baseline.json; do
    aws s3 cp "$name" "$prefix/$name" --only-show-errors --checksum-algorithm SHA256
    local_sha=$(sha256sum "$name" | cut -d ' ' -f 1)
    remote_sha=$(aws s3 cp "$prefix/$name" - --only-show-errors | sha256sum | cut -d ' ' -f 1)
    test "$local_sha" = "$remote_sha"
    printf '%s  %s\n' "$local_sha" "$prefix/$name"
  done > s3_receipt.txt.part
  mv s3_receipt.txt.part s3_receipt.txt
  aws s3 cp s3_receipt.txt "$prefix/s3_receipt.txt" --only-show-errors
  aws s3 cp "$prefix/s3_receipt.txt" - --only-show-errors | cmp - s3_receipt.txt
  cat s3_receipt.txt
)
echo S3_RESULTS_VERIFIED
"""


def main():
    files = {name: (shared.HERE / name).read_bytes() for name in (
        "finetune_fold1.py", "train_fold1_full.py", "train_fold1_smoke.py", "stage_g4.py",
    )}
    files.update({f"metadata/{name}": (shared.DATA / name).read_bytes() for name in (
        "fold1_train.csv", "fold1_val.csv", "fold1_norm_stats.json", "cache_sha256.csv",
    )})
    files["run.sh"] = REMOTE.encode()
    command = (
        f"mkdir -p ~/{RUN} && cd ~/{RUN} && tar xzf - && bash -n run.sh && "
        f"{{ tmux has-session -t ={RUN} 2>/dev/null || "
        f"tmux new-session -d -s {RUN} 'bash run.sh >> run.log 2>&1'; }} && tmux ls"
    )
    subprocess.run([*SSH, command], input=shared.archive(files), check=True, timeout=45)


if __name__ == "__main__":
    main()
