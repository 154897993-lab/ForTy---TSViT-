"""Deploy one PASTIS G4 fold per existing GPU with verified S3 checkpoints."""

import concurrent.futures
import hashlib
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "pastis-stage0" / "data"
RUN = "g4-folds2-5-20261215"
S3 = f"s3://paper1-forty-20261125-7a4c/pastis/{RUN}"
ENTRY = "train_g4.py"
HOME = Path.home()
TEMP = Path(os.environ["TEMP"])
HOSTS = [
    ["-F", str(TEMP / "codex-paper1-baseline-jump.conf"), "paper1-baseline-gpu1"],
    ["-F", str(TEMP / "codex-paper1-baseline-jump.conf"), "paper1-baseline-gpu2"],
    ["-F", "NUL", "-i", str(HOME / ".ssh/paper1-v72-east-forest-key.pem"), "ubuntu@184.73.81.241"],
    ["-F", str(TEMP / "codex-pastis-06209e35-ssh.conf"), "paper1-pastis-06209e35-private"],
]
PYTHONS = [
    "$HOME/paper1-forty-v54-eval/.venv-exact/bin/python",
    "$HOME/paper1-forty-v54/.venv-exact/bin/python",
    "/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python",
    "$HOME/pastis-g3-06209e35/.venv/bin/python",
]
UTAE = ["", "$HOME/pastis/utae-src", "$HOME/pastis-fold1-crosscheck-20261214/utae", "$HOME/pastis-g3-06209e35/utae"]
EXISTING = ["$HOME/pastis/stage0/cache"] * 2 + [
    "$HOME/pastis-fold1-crosscheck-20261214/stage/cache", "/opt/dlami/nvme/pastis-g3-06209e35/cache"
]


def ssh(index, command, payload=None):
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", *HOSTS[index], command],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90,
    )


def checked(result, label):
    if result.returncode:
        raise RuntimeError(f"{label}: {result.stderr.decode(errors='replace')[-450:]}")
    return result.stdout


def archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return stream.getvalue()


def sources(fold):
    def digest(name):
        return hashlib.sha256((DATA / name).read_bytes()).hexdigest()

    train, val, norm = (f"fold{fold}_{suffix}" for suffix in ("train.csv", "val.csv", "norm_stats.json"))
    smoke = (HERE / "train_fold1_smoke.py").read_text(encoding="utf-8")
    start = smoke.index("        if (self.manifest_sha != FOLD1_TRAIN_SHA")
    end = smoke.index("        self.mean =", start)
    smoke = smoke[:start] + f'''        if (self.manifest_sha != "{digest(train)}" or self.norm_sha != "{digest(norm)}"
                or norm["source_sha256"] != self.manifest_sha or norm["run"] != {fold} or norm["view"] != "clean"):
            raise ValueError("Frozen training inputs changed")
''' + smoke[end:]
    smoke = smoke.replace("metadata/fold1_train.csv", f"metadata/{train}").replace("metadata/fold1_norm_stats.json", f"metadata/{norm}")
    smoke = smoke.replace('len(ids) != 1455 or len(self.rows) != 1455 or {row["fold"] for row in self.rows} != {"1", "2", "3"}',
                          'len(ids) != len(self.rows) or len(ids) != norm["train_patches"] or {int(row["fold"]) for row in self.rows} != set(norm["train_folds"])')
    full = (HERE / "train_fold1_full.py").read_text(encoding="utf-8")
    full = full.replace("7a875414ef98d1a0e9b7b547b5c2d1a0c52b921dce2894d97b952a296513d4d4", digest(val))
    full = full.replace("metadata/fold1_val.csv", f"metadata/{val}")
    full = full.replace('len(rows) != 482 or len(ids) != 482 or ids & train_ids or {r["fold"] for r in rows} != {"4"}',
                        'not rows or len(ids) != len(rows) or ids & train_ids or len({r["fold"] for r in rows}) != 1 or {r["fold"] for r in rows} & {r["fold"] for r in training.rows}')
    full = full.replace('stage="G3", fold=1', f'stage="G4", fold={fold}').replace('train_patches=1455', 'train_patches=len(training.rows)').replace('val_patches=482', 'val_patches=len(validation.rows)').replace('G3_', 'G4_')
    full = full.replace('for epoch in range(len(history) + 1, args.epochs + 1):',
                        'remaining_epochs = range(len(history) + 1, args.epochs + 1)\n    if history and len(history) - best_epoch >= args.patience:\n        remaining_epochs = ()\n    for epoch in remaining_epochs:')
    backup = '''import hashlib
import json
import subprocess
from pathlib import Path


def backup(plan_path, key, path):
    plan = json.loads(plan_path.read_text())
    if "prefix" not in plan:
        from signed_checkpoint_s3 import backup as signed_backup
        return signed_backup(plan_path, key, path)
    remote = f"{plan['prefix']}/{key}"
    command = ["aws", "s3", "cp"]
    subprocess.run(command + [str(path), remote, "--only-show-errors", "--checksum-algorithm", "SHA256"], check=True)
    with path.open("rb") as source:
        expected = hashlib.file_digest(source, "sha256").hexdigest()
    with subprocess.Popen(command + [remote, "-", "--only-show-errors"], stdout=subprocess.PIPE) as process:
        actual = hashlib.file_digest(process.stdout, "sha256").hexdigest()
        if process.wait() or actual != expected:
            raise RuntimeError(f"S3 readback failed: {key}")
    print(f"S3_CHECKPOINT_VERIFIED {key} {actual}", flush=True)
'''
    return {ENTRY: full.encode(), "train_fold1_smoke.py": smoke.encode(), "checkpoint_s3.py": backup.encode(),
            "signed_checkpoint_s3.py": (HERE / "checkpoint_s3.py").read_bytes(), "stage_g4.py": (HERE / "stage_g4.py").read_bytes(),
            **{f"metadata/{name}": (DATA / name).read_bytes() for name in (train, val, norm, "cache_sha256.csv")}}


def launch(index):
    fold = index + 2
    work = f"$HOME/pastis-{RUN}-fold{fold}"
    prefix = f"{S3}/fold{fold}"
    files = sources(fold)
    cache = EXISTING[index] if index < 2 else f"/opt/dlami/nvme/pastis-{RUN}-fold{fold}/cache"
    utae = UTAE[index] or "$PWD/utae"
    check = 'git clone --quiet https://github.com/VSainteuf/utae-paps.git utae' if not UTAE[index] else ":"
    run = f'''#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd "{work}"
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
trap 'rc=$?; echo "G4_FAILED fold={fold} line=$LINENO status=$rc"; exit "$rc"' ERR
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 AWS_PAGER=""
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python="{PYTHONS[index]}"
"$python" -c 'import torch, numpy; assert torch.__version__ == "2.13.0+cu126" and torch.cuda.is_available()'
python3 stage_g4.py {fold} "{cache}" "{EXISTING[index]}" > stage.log 2>&1 &
stager=$!
if [[ ! -d "{utae}/.git" ]]; then {check}; fi
if [[ "$(git -C "{utae}" rev-parse HEAD)" != 987874e27a98bb399277f2d55eb010744d26f881 ]]; then
  if [[ "{utae}" != "$PWD/utae" ]]; then exit 3; fi
  git -C "{utae}" checkout --quiet 987874e27a98bb399277f2d55eb010744d26f881
fi
wait "$stager"
for group in DualSup CACstar; do
  test ! -s "$group/receipt.json" || continue
  "$python" {ENTRY} --stage0 "$PWD" --utae "{utae}" --epochs 100 --patience 20 --backup-plan backup-plan.json --output "$group" --group "$group"
done
echo G4_FOLD_COMPLETE {fold}
'''
    files["run.sh"] = run.encode()
    if index != 3:
        files["backup-plan.json"] = ('{"prefix":"' + prefix + '"}').encode()
    else:
        import csv
        ids = set()
        for split in ("train", "val"):
            ids.update(str(int(row["patch_id"])) for row in csv.DictReader(io.StringIO(files[f"metadata/fold{fold}_{split}.csv"].decode("utf-8-sig"))))
        import json
        sign = '''import sys,json,boto3
from botocore.config import Config
s=boto3.client("s3",region_name="us-west-2",config=Config(signature_version="s3v4")); ids=json.load(sys.stdin); b="paper1-forty-20261125-7a4c"
def url(action,key):return s.generate_presigned_url(action,Params={"Bucket":b,"Key":key},ExpiresIn=43200)
d={i:url("get_object",f"pastis/v72-stage0-proxy-20261213/cache/{i}.npz") for i in ids}
p={f"{g}/{n}": {a:url(f"{a}_object",f"pastis/g4-folds2-5-20261215/fold5/{g}/{n}") for a in ("get","put")} for g in ("DualSup","CACstar") for n in ("last.pt","best.pt","history.json","receipt.json")}
print(json.dumps([d,p]))
'''
        import base64
        code = base64.b64encode(sign.encode()).decode()
        command = f'''python3 -c 'import base64;exec(base64.b64decode("{code}"))' '''
        signed = ssh(0, command, json.dumps(sorted(ids)).encode())
        if signed.returncode:
            signed = ssh(2, command, json.dumps(sorted(ids)).encode())
        downloads, backup_plan = json.loads(checked(signed, "sign scoped S3 URLs"))
        files["download_urls.json"] = json.dumps(downloads).encode()
        files["backup-plan.json"] = json.dumps(backup_plan).encode()
    checked(ssh(index, f'umask 077; mkdir -p "{work}" && tar xzf - -C "{work}"', archive(files)), f"deploy fold {fold}")
    session = f"pastis-g4-fold{fold}"
    command = f'''cd "{work}" && (tmux has-session -t {session} 2>/dev/null || tmux new-session -d -s {session} "bash run.sh >>run.log 2>&1") && tmux ls'''
    return f"Fold {fold}: " + checked(ssh(index, command), "start queue").decode().strip()


if __name__ == "__main__":
    indices = [int(x) - 2 for x in sys.argv[1:]] or range(4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(launch, index): index + 2 for index in indices}
        for future in concurrent.futures.as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as error:
                print(f"Fold {futures[future]}: {error}", flush=True)
