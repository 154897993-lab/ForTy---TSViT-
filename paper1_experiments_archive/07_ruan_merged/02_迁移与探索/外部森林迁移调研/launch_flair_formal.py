import io,sys,json,tarfile,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

r=Path.cwd()
manifest=r/"flair_main_frozen_candidates.json"
spec=json.loads(manifest.read_text())
assert spec["counts"]=={"train":7500,"valid":1000,"test":1500}
assert len({(p["roi"],p["date"]) for p in spec["records"]})==10000
assert len(list((r/"flair_prepared_snapshot").glob("*_observations.csv")))==74
manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
send_full_manifest="--s3-manifest" not in sys.argv[1:]
sys.path.insert(0,str(next(r.parent.rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts
payload=io.BytesIO()
with tarfile.open(fileobj=payload,mode="w:gz") as bundle:
    if send_full_manifest:
        bundle.add(manifest,arcname="formal_manifest.json")
    for n in ("flair_formal_stage.py","flair_formal_train.py","FLAIR-HUB_官方划分空间重叠核查.csv"):
        bundle.add(r/n,arcname=n)

def start(i):
    side=i+1
    groups=("A DualSup ACloudAug","CACstar CACNoKL")[i]
    command=f"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
incoming=$(mktemp -d)
tar xzf - -C "$incoming"
if [ ! -s "$incoming/formal_manifest.json" ]; then
  aws s3 cp "s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/formal-v1/{manifest_sha}/formal_manifest.json" "$incoming/formal_manifest.json" --only-show-errors
fi
printf '%s  %s\n' '{manifest_sha}' "$incoming/formal_manifest.json" | sha256sum -c -
if ! tmux has-session -t flair-formal-{side} 2>/dev/null; then
  cp "$incoming/formal_manifest.json" "$incoming/flair_formal_stage.py" "$incoming/flair_formal_train.py" .
fi
cat > run-formal.sh <<'SH'
set -euo pipefail
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch,numpy; assert torch.cuda.is_available()'; then break; fi
done
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
manifest_sha=$(sha256sum formal_manifest.json | cut -d ' ' -f 1)
prefix="s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/formal-v1/$manifest_sha"
if [ {side} = 1 ]; then aws s3 cp formal_manifest.json "$prefix/formal_manifest.json" --only-show-errors --checksum-algorithm SHA256; fi
"$py" -u flair_formal_stage.py {side} development
for seed in 13 14 15; do
 for group in {groups}; do
  if [ ! -s "formal_runs/$group/seed$seed/valid_receipt.txt" ]; then
   "$py" -u flair_formal_train.py train "$group" "$seed"
  fi
 done
done
printf '%s\n' "$manifest_sha" > training_complete_gpu{side}.txt
aws s3 cp training_complete_gpu{side}.txt "$prefix/training_complete_gpu{side}.txt" --only-show-errors
peer=$((3-{side}))
for attempt in $(seq 1 720); do
  if aws s3 cp "$prefix/training_complete_gpu$peer.txt" - --only-show-errors 2>/dev/null | grep -qx "$manifest_sha"; then break; fi
  sleep 15
done
aws s3 cp "$prefix/training_complete_gpu$peer.txt" - --only-show-errors | grep -qx "$manifest_sha"
"$py" -u flair_formal_stage.py {side} test
for seed in 13 14 15; do
 for group in {groups}; do
  if [ ! -s "formal_runs/$group/seed$seed/test_receipt.txt" ]; then
   "$py" -u flair_formal_train.py test "$group" "$seed"
  fi
 done
done
echo ALL_FORMAL_RUNS_S3_VERIFIED_GPU{side}
SH
if ! tmux has-session -t flair-formal-{side} 2>/dev/null; then
 tmux new-session -d -s flair-formal-{side} 'bash run-formal.sh > formal.log 2>&1'
fi
tmux ls
tail -6 formal.log
"""
    for _ in range(4):
        try:
            print(side,hosts.ssh(i,command,payload.getvalue()).decode(),flush=True)
            return True
        except Exception as e:
            print(side,getattr(e,"stdout",b"").decode(),getattr(e,"stderr",b"").decode(),flush=True)
    return False

with ThreadPoolExecutor(2) as p:
    assert all(list(p.map(start,[int(n)-1 for n in sys.argv[1:] if n.isdigit()] or (0,1))))
