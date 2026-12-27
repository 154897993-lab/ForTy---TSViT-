#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
W=$HOME/paper1-forty-v54
DATA=/opt/dlami/nvme/paper1-forty-v54
PY=$W/.venv-exact/bin/python
IN=$W/inputs
REMOTE=s3://paper1-forty-20261125-7a4c/forty_v1/checkpoints/ruan-v54-oregon
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 AWS_PAGER="" AWS_MAX_ATTEMPTS=5
cd "$W"
exec 9>"$W/gpu-queue.lock"
flock -n 9
trap 'rc=$?; echo "$(date -Is) QUEUE_FAILED line=$LINENO status=$rc"; exit "$rc"' ERR

for marker in exact-env.ready source.ready validation.tars.ready train.tars.ready; do
    until [[ -f "$marker" ]]; do
        echo "$(date -Is) Waiting for $marker"
        sleep 45
    done
done
printf '%s\n' "$(date -Is) Checking frozen inputs"
test "$(git -C repo rev-parse HEAD)" = 55aa0d506c5998301b301d57e55cf22d6e38e6c5
sha256sum -c <<'SUMS'
19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da  repo/cloud_haze_v2.py
6228de58d8b66059cc2e4b6f37fbd10c59ed4c0b9ec7b5877a921cb756091863  repo/train_v72.py
930327c8465296118ddd2e9b7dfafb2e4c6921f1ef71045eb8beaff1422b24f0  repo/v72_losses.py
aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e  inputs/train_parent.csv
9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3  inputs/validation_manifest.csv
17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8  inputs/val_2000.csv
bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0  inputs/norm_stats.json
5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2  train/DualSup13/best.pt
SUMS
"$PY" - "$DATA" <<'PYTHON'
import csv, json, re, sys
from pathlib import Path

root = Path(sys.argv[1])
sample_ids = {}
for name, split, count in (
    ("train_parent.csv", "train", 160191),
    ("validation_manifest.csv", "validation", 19661),
    ("val_2000.csv", "validation", 2000),
):
    ids, files = set(), set()
    with (Path("inputs") / name).open(newline="") as handle:
        for row in csv.DictReader(handle):
            sid = int(row["sample_id"])
            assert sid not in ids and row["split"] == split, row
            assert re.fullmatch(rf"forty_v1/v72-staging-20261130/{split}/\d{{5}}\.tar", row["archive_key"])
            assert row["archive_member"] == f"{sid}.npz"
            ids.add(sid)
            files.add(root / split / Path(row["archive_key"]).name)
    assert len(ids) == count
    assert all(path.is_file() and path.stat().st_size > 0 for path in files)
    sample_ids[name] = ids
assert sample_ids["train_parent.csv"].isdisjoint(sample_ids["validation_manifest.csv"])
assert sample_ids["val_2000.csv"] <= sample_ids["validation_manifest.csv"]
for location in ("eval/DualSup13_val19661/eval_summary.json", "scg/DualSup13_val19661/scg_interface_check.json"):
    data = json.loads(Path(location).read_text())
    assert data["split"] == "validation" and data["official_test_accessed"] is False
    assert data["checkpoint_sha256"] == "5c8159d9254fba1bff175da18dfde6e4ff02bdb0b32724216040783e67cc50d2"
PYTHON

for seed in 20261114 20261115; do
    run=DualSup${seed: -2}
    out="$W/train/$run"
    mkdir -p "$out" "$W/handoff/$run"
    resume=()
    if [[ -s "$out/last.pt" ]]; then
        resume=(--resume)
    elif [[ "$run" == DualSup14 ]]; then
        echo "Missing required DualSup14 checkpoint"
        exit 1
    fi

    if ! "$PY" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(not (p.is_file() and json.loads(p.read_text()).get("training_completed") is True))' "$out/run_summary.json"; then
        test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
        printf '%s TRAIN_START %s resume=%s\n' "$(date -Is)" "$run" "${resume[*]}"
        cd "$W/repo"
        "$PY" -u train_v72.py --group DualSup --seed "$seed" --output "$out" \
            --device cuda:0 --precision float32 --base-channels 16 --epochs 25 \
            --batch-size 32 --eval-batch-size 32 --workers 4 --storage tar_npz \
            --scale-mode reflectance --skip-sha256-check --data-root "$DATA" \
            --train-manifest "$IN/train_parent.csv" --monitor-val-manifest "$IN/val_2000.csv" \
            --select-val-manifest "$IN/validation_manifest.csv" --norm-stats "$IN/norm_stats.json" \
            --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 \
            --grad-clip-norm 10.0 --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200 \
            "${resume[@]}" >> "$W/logs/$run.train.log" 2>&1
        cd "$W"
    fi

    for name in best.pt epoch_25.pt run_summary.json; do
        aws s3 cp "$out/$name" "$REMOTE/$run/$name" --only-show-errors --checksum-algorithm SHA256
    done

    "$PY" - "$out" "$W/handoff/$run/handoff.json" "$REMOTE/$run/best.pt" <<'PYTHON'
import hashlib, json, sys
from pathlib import Path
out, destination = map(Path, sys.argv[1:3])
report = json.loads((out / "run_summary.json").read_text())
assert report["training_completed"] is True and report["last_completed_epoch"] == 25
with (out / "best.pt").open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
assert digest == report["best_pt_sha256"]
payload = dict(model=out.name, sha256=digest, final_epoch=25,
               selected_epoch=report["selected_last3_epoch"],
               checkpoint=str(out / "best.pt"), checkpoint_s3=sys.argv[3],
               split="validation", official_test_accessed=False)
destination.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PYTHON
    aws s3 cp "$W/handoff/$run/handoff.json" "$REMOTE/$run/handoff.json" --only-show-errors
    printf '%s EVAL_START %s\n' "$(date -Is)" "$run"
    for kind in eval scg; do
        if [[ "$kind" == eval ]]; then
            script=eval_single_fast_2c1.py
            batch=8
            summary=eval_summary.json
        else
            script=eval_scg_single_2c2.py
            batch=16
            summary=scg_interface_check.json
        fi
        target="$W/$kind/${run}_val19661"
        if [[ ! -s "$target/$summary" ]]; then
            "$PY" -u "$W/scripts/$script" --checkpoint "$out/best.pt" \
                --output "$target" --val-manifest "$IN/validation_manifest.csv" \
                --norm-stats "$IN/norm_stats.json" --data-root "$DATA" \
                --batch-size "$batch" --workers 4 --device cuda:0 >> "$W/logs/$run.$kind.log" 2>&1
        fi
        aws s3 cp "$target" "$REMOTE/$run/$kind/" --recursive --only-show-errors
    done
    printf '%s MODEL_DONE %s\n' "$(date -Is)" "$run"
done

