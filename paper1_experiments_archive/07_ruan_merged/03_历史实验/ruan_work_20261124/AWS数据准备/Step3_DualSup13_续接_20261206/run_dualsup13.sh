#!/usr/bin/env bash
# Run on GPU-B after the frozen repository, inputs and data have been copied.
set -Eeuo pipefail
umask 077
W=$HOME/paper1-v72/step3_160k_ruan
IN=$W/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
OUT=$W/train/DualSup13
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

cd "$W"
mkdir -p logs fastcheck handoff
exec 9>pipeline.lock
flock -n 9
trap 'rc=$?; printf "%s DUALSUP13_FAILED line=%s exit=%s\n" "$(date -Is)" "$LINENO" "$rc"; exit "$rc"' ERR

test "$(git -C repo rev-parse HEAD)" = 55aa0d506c5998301b301d57e55cf22d6e38e6c5
sha256sum -c <<'SUMS'
19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da  repo/cloud_haze_v2.py
6228de58d8b66059cc2e4b6f37fbd10c59ed4c0b9ec7b5877a921cb756091863  repo/train_v72.py
930327c8465296118ddd2e9b7dfafb2e4c6921f1ef71045eb8beaff1422b24f0  repo/v72_losses.py
aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e  inputs/train_parent.csv
9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3  inputs/validation_manifest.csv
17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8  inputs/val_2000.csv
bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0  inputs/norm_stats.json
SUMS
"$PY" - "$DATA" <<'PYTHON'
import csv
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name, split, count in (("train_parent.csv", "train", 160191),
                           ("validation_manifest.csv", "validation", 19661)):
    ids = set()
    with (Path("inputs") / name).open(newline="") as source:
        for row in csv.DictReader(source):
            sid = int(row["sample_id"])
            assert sid not in ids and row["split"] == split
            name = f"{sid}.npz"
            assert row["archive_member"] == name
            assert re.fullmatch(rf"forty_v1/v72-staging-20261130/{split}/\d{{5}}\.tar",
                                row["archive_key"])
            cached = root / split / name
            assert cached.is_file() and cached.stat().st_size == int(row["npz_bytes"]), cached
            ids.add(sid)
    assert len(ids) == count
    print("Verified local", split, count)
PYTHON
test -s scripts/ruan_fastcheck_160k.py
test -s scripts/eval_single_fast_2c1.py

checkpoint_epoch() {
    "$PY" - "$1" <<'PYTHON'
import sys
import torch
d = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert d["group"] == "DualSup" and d["seed"] == 20261113
print(d["epoch"])
PYTHON
}

for end_epoch in 8 16 25; do
    last_epoch=0
    if [[ -s "$OUT/last.pt" ]]; then
        last_epoch=$(checkpoint_epoch "$OUT/last.pt")
    fi
    if (( last_epoch < end_epoch )); then
        free_check=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        [[ -z "$free_check" ]]
        args=()
        if (( last_epoch > 0 )); then args+=(--resume); fi
        if (( end_epoch < 25 )); then args+=(--stop-after-epoch "$end_epoch"); fi
        printf '%s TRAIN_START DualSup13 %s->%s\n' "$(date -Is)" "$last_epoch" "$end_epoch"
        (
            cd "$W/repo"
            "$PY" -u train_v72.py --group DualSup --seed 20261113 --output "$OUT" \
                --device cuda:0 --precision float32 --base-channels 16 --epochs 25 \
                --batch-size 32 --eval-batch-size 32 --workers 4 --storage tar_npz \
                --scale-mode reflectance --skip-sha256-check --data-root "$DATA" \
                --train-manifest "$IN/train_parent.csv" --monitor-val-manifest "$IN/val_2000.csv" \
                --select-val-manifest "$IN/validation_manifest.csv" --norm-stats "$IN/norm_stats.json" \
                --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 \
                --grad-clip-norm 10.0 --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200 "${args[@]}"
        ) >>"$W/logs/DualSup13.train.log" 2>&1
    fi
    if (( end_epoch == 25 )); then continue; fi
    label="$((end_epoch*5))k"
    point="$W/fastcheck/DualSup13.$label"
    if [[ ! -s "$point.json" ]]; then
        if [[ ! -s "$point.pt" ]]; then
            test "$(checkpoint_epoch "$OUT/last.pt")" = "$end_epoch"
            cp "$OUT/last.pt" "$point.tmp"
            mv "$point.tmp" "$point.pt"
        fi
        "$PY" -u "$W/scripts/ruan_fastcheck_160k.py" --checkpoint "$point.pt" \
            --data-root "$DATA" --val-manifest "$IN/val_2000.csv" --device cuda:0 --output "$point.json" \
            >>"$W/logs/DualSup13.fastcheck.log" 2>&1
    fi
    "$PY" - "$point.json" "$end_epoch" <<'PYTHON'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as receipt:
    r = json.load(receipt)
assert r["group"] == "DualSup" and r["seed"] == 20261113 and r["epoch"] == int(sys.argv[2])
assert r["split"] == "validation" and r["official_test_accessed"] is False and r["samples"] == 2000
print(f'FASTCHECK DualSup13 epoch={r["epoch"]} S0={r["S0"]} F_cloud={r["F_cloud"]}')
PYTHON
done

"$PY" - "$OUT" "$W/handoff/DualSup13.json" <<'PYTHON'
import hashlib
import json
import sys
from pathlib import Path

output, handoff = map(Path, sys.argv[1:])
report = json.loads((output / "run_summary.json").read_text())
assert report["training_completed"] and report["last_completed_epoch"] == 25
best = output / "best.pt"
with best.open("rb") as checkpoint:
    digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
assert digest == report["best_pt_sha256"]
tmp = handoff.with_suffix(".tmp")
tmp.write_text(json.dumps({"group": "DualSup", "seed": 20261113, "final_epoch": 25,
                           "checkpoint": str(best), "sha256": digest,
                           "selected_epoch": report["selected_last3_epoch"]}, indent=2) + "\n")
tmp.replace(handoff)
PYTHON
printf '%s TRAIN_DONE DualSup13\n' "$(date -Is)"

