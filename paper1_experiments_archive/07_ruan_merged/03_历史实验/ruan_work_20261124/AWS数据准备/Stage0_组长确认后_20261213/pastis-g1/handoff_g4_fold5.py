"""Move an unfinished Fold 5 CACstar run from L4 to a free Oregon GPU."""

import json
import sys
import time

from launch_g4 import PYTHONS, RUN, S3, archive, checked, ssh, sources
from prepare_g4_fold5_handoff import portable_sources


SOURCE = f"$HOME/pastis-{RUN}-fold5"
TARGET = f"$HOME/pastis-{RUN}-fold5-handoff"
TARGET_SESSION = "pastis-g4-fold5-handoff"
PREFIX = f"{S3}/fold5"


def prepare(target):
    files = sources(5)
    files.update(portable_sources())
    files["backup-plan.json"] = json.dumps(dict(prefix=PREFIX)).encode()
    code = f'''#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "{TARGET}"
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 AWS_PAGER=""
python="{PYTHONS[target]}"
for attempt in 1 2 3; do
  if "$python" train_g4_portable.py --stage0 "$PWD" --utae utae --epochs 100 --patience 20 \
    --backup-plan backup-plan.json --output CACstar --group CACstar >>train.log 2>&1; then
    echo "G4_HANDOFF_COMPLETE"; exit 0
  fi
  tail -n 25 train.log | grep -iqE 'timed out|connection (reset|aborted|closed)|temporarily unavailable|SlowDown|ServiceUnavailable|HTTP (429|500|502|503|504)|Could not connect|ReadTimeout|RemoteDisconnected' || exit 1
  sleep "$((attempt * 10))"
done
exit 1
'''
    files["resume.sh"] = code.encode()
    cache = 'ln -sfn "$HOME/pastis/stage0/cache" cache'
    if target == 2:
        utae = 'ln -sfn "$HOME/pastis-fold1-crosscheck-20261214/utae" utae'
        storage = '/opt/dlami/nvme/pastis-g4-folds2-5-20261215-fold5-handoff/cache'
        prior = '/opt/dlami/nvme/pastis-g4-folds2-5-20261215-fold4/cache'
        cache = f'''if [[ ! -s cache_stage.ready ]] && ! tmux has-session -t =pastis-g4-stage5-handoff 2>/dev/null; then
          tmux new-session -d -s pastis-g4-stage5-handoff "python3 stage_g4.py 5 {storage} {prior} >cache_stage.log 2>&1 && echo ready >cache_stage.ready"
        fi'''
    elif target == 1:
        utae = 'ln -sfn "$HOME/pastis/utae-src" utae'
    else:
        utae = 'ln -sfn "$HOME/pastis-g4-folds2-5-20261215-fold2/utae" utae'
    command = f'''umask 077; mkdir -p "{TARGET}" && cd "{TARGET}" && tar xzf - &&
{utae} &&
test "$(git -C utae rev-parse HEAD)" = 987874e27a98bb399277f2d55eb010744d26f881 &&
bash -n resume.sh && python3 -m py_compile train_g4_portable.py &&
{cache}'''
    checked(ssh(target, command, archive(files)), "prepare destination")


def transfer_checkpoint(target, receipt):
    marker = json.dumps(receipt)
    command = f'''set -e; cd "{TARGET}"; mkdir -p CACstar
for file in last.pt best.pt history.json; do
  aws s3 cp "{PREFIX}/CACstar/$file" "CACstar/$file.tmp" --only-show-errors
  mv "CACstar/$file.tmp" "CACstar/$file"
done
test "$(sha256sum CACstar/last.pt | cut -d ' ' -f1)" = "{receipt['last_sha256']}"
test "$(sha256sum CACstar/best.pt | cut -d ' ' -f1)" = "{receipt['best_sha256']}"
printf '%s\n' '{marker}' > CACstar/handoff_receipt.json
aws s3 cp CACstar/handoff_receipt.json "{PREFIX}/CACstar/handoff_receipt.json" --only-show-errors --checksum-algorithm SHA256
tmux new-session -d -s {TARGET_SESSION} 'bash resume.sh >>resume.log 2>&1'
'''
    checked(ssh(target, command), "verify saved checkpoint and start on destination")


def handoff(target):
    prepare(target)
    if target == 2:
        checked(ssh(target, f'test -s "{TARGET}/cache_stage.ready"'), "readiness of Virginia cache")
    idle = 'test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"'
    checked(ssh(target, idle), "destination GPU must be idle")
    request = f'''cd "{SOURCE}" && test -s CACstar/last.pt && test ! -e CACstar/receipt.json &&
tmux has-session -t =pastis-g4-fold5 && touch CACstar/pause_after_epoch'''
    checked(ssh(3, request), "request source checkpoint at the next epoch boundary")
    print("Fold 5 stopping at next verified epoch boundary", flush=True)
    for _ in range(36):
        check = ssh(3, f'''cd "{SOURCE}" && ! tmux has-session -t =pastis-g4-fold5 2>/dev/null &&
{idle} && cat CACstar/handoff_ready.json''')
        if check.returncode == 0:
            receipt = json.loads(check.stdout)
            assert all(len(receipt[key]) == 64 and all(c in "0123456789abcdef" for c in receipt[key])
                       for key in ("last_sha256", "best_sha256"))
            receipt.update(source="Virginia L4", destination="Virginia A10G" if target == 2 else f"Oregon {target + 1}")
            transfer_checkpoint(target, receipt)
            label = "Virginia A10G" if target == 2 else f"Oregon {target + 1}"
            print(f"Fold 5 CACstar: epoch {receipt['epoch']} verified, queued continuation on {label}")
            return
        if ssh(3, f'test -s "{SOURCE}/CACstar/receipt.json"').returncode == 0:
            print("Fold 5 CACstar completed on L4 before handoff")
            return
        time.sleep(5)
    raise RuntimeError("Source did not stop at a verified epoch boundary")


if __name__ == "__main__":
    index = int(sys.argv[1]) - 1
    if index not in (0, 1, 2):
        raise ValueError("Expected 1 or 2 for Oregon, or 3 for Virginia A10G")
    if "--prepare" in sys.argv:
        prepare(index)
        print(f"GPU {index + 1} continuation environment prepared")
    else:
        handoff(index)
