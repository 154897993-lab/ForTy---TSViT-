"""Run Fold 2–5 CAC* continuations on the two Oregon instances."""

import concurrent.futures
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import launch_g4 as shared


RUN = "pastis-cac-finetune-folds2-5-20261216"
DELIVERY = shared.HERE.parents[1] / "ForTy160k与PASTIS_交付_20261214"
HOSTS = (
    ("54.203.241.42", "18.237.94.123", (2, 3)),
    ("34.212.23.103", "34.219.34.96", (4, 5)),
)

RUNNER = r"""#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "RUN_FAILED line=$LINENO status=$?"' ERR
umask 077
export AWS_PAGER="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
base=$PWD
cache=/opt/dlami/nvme/pastis-cac-finetune-20261216/cache
mkdir -p "$cache"
prefix=s3://paper1-forty-20261125-7a4c/pastis/cac-finetune-folds2-5-20261216
py=
for candidate in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import torch, numpy; assert torch.cuda.is_available(); assert torch.__version__ == "2.13.0+cu126"'; then
    py=$candidate
    break
  fi
done
if [[ -z "$py" ]]; then
  venv=/opt/dlami/nvme/pastis-cac-finetune-20261216/venv
  python3 -m venv "$venv"
  py="$venv/bin/python"
  "$py" -m pip install --disable-pip-version-check numpy boto3 > pip.log 2>&1
  "$py" -m pip install --disable-pip-version-check torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126 >> pip.log 2>&1
fi
"$py" -c 'import torch; assert torch.cuda.is_available(); print("CUDA_READY",torch.__version__)'
pinned=987874e27a98bb399277f2d55eb010744d26f881
utae="$HOME/pastis/utae-src"
if [[ "$(git -C "$utae" rev-parse HEAD 2>/dev/null || true)" != "$pinned" ]]; then
  utae="$base/utae"
  if [[ ! -d "$utae/.git" ]]; then git clone --quiet https://github.com/VSainteuf/utae-paps.git "$utae"; fi
  git -C "$utae" checkout --quiet "$pinned"
fi
for fold in "$@"; do
  echo "FOLD_START $fold $(date -Is)"
  cd "$base/fold$fold"
  read -r sha uri < weight_source.txt
  if ! [[ -s frozen.pt ]]; then
    aws s3 cp "$uri/best.pt" frozen.pt.part --only-show-errors
    printf '%s  %s\n' "$sha" frozen.pt.part | sha256sum -c -
    mv frozen.pt.part frozen.pt
  fi
  printf '%s  %s\n' "$sha" frozen.pt | sha256sum -c -
  if [[ ! -s output/result.json ]]; then
    "$py" stage_g4.py "$fold" "$cache" "$HOME/pastis/stage0/cache" > stage.log 2>&1
    tail -n 1 stage.log
    "$py" finetune.py --stage0 "$PWD" --utae "$utae" --initial frozen.pt --output output
  fi
  (
    cd output
    for name in finetuned.pt result.json baseline.json; do
      uri="$prefix/fold$fold/$name"
      aws s3 cp "$name" "$uri" --only-show-errors --checksum-algorithm SHA256
      local_sha=$(sha256sum "$name" | cut -d ' ' -f 1)
      remote_sha=$(aws s3 cp "$uri" - --only-show-errors | sha256sum | cut -d ' ' -f 1)
      test "$local_sha" = "$remote_sha"
      printf '%s  %s\n' "$local_sha" "$uri"
    done > s3_receipt.txt.part
    mv s3_receipt.txt.part s3_receipt.txt
    aws s3 cp s3_receipt.txt "$prefix/fold$fold/s3_receipt.txt" --only-show-errors
    aws s3 cp "$prefix/fold$fold/s3_receipt.txt" - --only-show-errors | cmp - s3_receipt.txt
  )
  echo "FOLD_S3_VERIFIED $fold $(date -Is)"
done
echo OREGON_QUEUE_COMPLETE
"""


def roster():
    with zipfile.ZipFile(next(DELIVERY.glob("PASTIS_Table4_*.zip"))) as archive:
        return {r["fold"]: r for r in json.loads(archive.read("frozen_weights.json")) if r["group"] == "CACstar"}


def ssh(index, command, payload=None):
    ip, previous_ip, _ = HOSTS[index]
    known = Path.home() / f".ssh/paper1-oregon-{index + 1}-known_hosts"
    key = Path.home() / ".ssh/paper1-oregon-access-ed25519"
    return subprocess.run(
        ["ssh", "-F", "NUL", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "-o", "ConnectTimeout=9", "-o", f"HostKeyAlias={previous_ip}", "-o", f"UserKnownHostsFile={known}",
         "-i", str(key), f"ubuntu@{ip}", command],
        input=payload, capture_output=True, check=True, timeout=55,
    ).stdout


def fold_sources(fold, weights):
    sources = shared.sources(fold)
    sources["train_fold1_full.py"] = sources.pop(shared.ENTRY)
    source = (shared.HERE / "finetune_fold1.py").read_text(encoding="utf-8")
    substitutions = {
        "f98947b218d82a167f529583897ed63af6d03ed330ca35163e0154bb9a8edb4c": weights["best_sha256"],
        'checkpoint["epoch"] != 87': f'checkpoint["epoch"] != {weights["selected_epoch"]}',
        "initial_epoch=87": f'initial_epoch={weights["selected_epoch"]}',
        "fold=1, stage=": f"fold={fold}, stage=",
        "metadata/fold1_val.csv": f"metadata/fold{fold}_val.csv",
        "Fold 1": f"Fold {fold}",
    }
    for old, new in substitutions.items():
        if old not in source:
            raise ValueError(f"Missing Fold 1 template field: {old}")
        source = source.replace(old, new)
    compile(source, "finetune.py", "exec")
    sources["finetune.py"] = source.encode()
    sources["weight_source.txt"] = f'{weights["best_sha256"]} {weights["s3"]}\n'.encode()
    return {f"fold{fold}/{name}": data for name, data in sources.items()}


def launch(index, weights):
    folds = HOSTS[index][2]
    files = {"run.sh": RUNNER.encode()}
    for fold in folds:
        files.update(fold_sources(fold, weights[fold]))
    args = " ".join(map(str, folds))
    command = (
        f"mkdir -p ~/{RUN} && cd ~/{RUN} && tar xzf - && bash -n run.sh && "
        f"{{ tmux has-session -t ={RUN} 2>/dev/null || "
        f"tmux new-session -d -s {RUN} 'bash run.sh {args} >> run.log 2>&1'; }} && tmux ls"
    )
    return ssh(index, command, shared.archive(files)).decode().strip()


def main():
    weights = roster()
    indexes = [int(arg) - 1 for arg in sys.argv[1:]] or list(range(len(HOSTS)))
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(indexes)) as pool:
        runs = {pool.submit(launch, index, weights): index for index in indexes}
        for future in concurrent.futures.as_completed(runs):
            index = runs[future]
            try:
                print(f"Oregon {index + 1}: {future.result()}", flush=True)
            except subprocess.CalledProcessError as exc:
                print(f"Oregon {index + 1}: {exc.stderr.decode(errors='replace').strip()}", flush=True)
                failed = True
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
