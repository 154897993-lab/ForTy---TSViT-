from pathlib import Path
import io,sys,tarfile
from concurrent.futures import ThreadPoolExecutor

folder=Path(__file__).resolve().parent
root=folder.parent
sys.path.insert(0,str(next(root.rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts
engine=next(root.glob("*/AWS*/Step2A*/_source/cloud_haze_v2.py"))
payload=io.BytesIO()
with tarfile.open(fileobj=payload,mode="w") as tar:
    for p in (engine,folder/"external_pilot.py",folder/"frozen_evaluation.py"):
        tar.add(p,arcname=p.name)
prefix="s3://paper1-forty-20261125-7a4c/external-forest/cloudsen12-ablation-v1"
work="/opt/dlami/nvme/external-forest-ablation-v1"
common=f"""set -euo pipefail
cd {work}
export CLOUDSEN_EXPANDED=1 CLOUDSEN_ABLATION=1
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch,numpy; assert torch.cuda.is_available()'; then break; fi
done
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
"""
stage_one=f"""set -euo pipefail
extended=/opt/dlami/nvme/external-forest-expanded-v1
"$HOME/paper1-forty-v54-eval/.venv-exact/bin/python" -c 'import json; print("\\n".join(json.load(open("'"$extended"'/data/manifest.json"))))' > used-data.txt
tar -cf train-data.tar -C "$extended" -T used-data.txt -C "$extended" data/manifest.json
sha256sum train-data.tar > train-data.sha256
aws s3 cp train-data.tar {prefix}/staging/train-data.tar --only-show-errors --checksum-algorithm SHA256
aws s3 cp train-data.sha256 {prefix}/staging/train-data.sha256 --only-show-errors
echo ABLATION_DATA_PUBLISHED
"""
stage_two=f"""for attempt in $(seq 1 90); do
 if aws s3 cp {prefix}/staging/train-data.sha256 train-data.sha256.part --only-show-errors 2>/dev/null; then
  mv train-data.sha256.part train-data.sha256
  break
 fi
 sleep 5
done
test -s train-data.sha256
aws s3 cp {prefix}/staging/train-data.tar train-data.tar --only-show-errors
sha256sum -c train-data.sha256
tar -xf train-data.tar
test -s data/manifest.json
echo ABLATION_DATA_VERIFIED
"""
def launch(i):
    group=("ACloudAug","CACNoKL")[i]
    session=f"forest-ablation-{i+1}"
    if i==0:
        stage="""ln -sfn /opt/dlami/nvme/external-forest-expanded-v1/data data
tmux has-session -t forest-ablation-transfer 2>/dev/null || tmux new-session -d -s forest-ablation-transfer 'bash snapshot.sh > snapshot.log 2>&1'
"""
        finish=""
    else:
        stage=stage_two
        finish=f"""for seed in 13 14 15; do
 for attempt in $(seq 1 120); do
  if aws s3 cp "{prefix}/seed$seed/ACloudAug_receipt.txt" - --only-show-errors >/dev/null 2>&1; then break; fi
  sleep 5
 done
done
test_root=/opt/dlami/nvme/external-forest-independent-v1
for p in "$test_root"/data/*.npz "$test_root"/data/test_manifest.json; do ln -sf "$p" "data/${{p##*/}}"; done
cp "$test_root/used-rois.txt" .
"$py" -u frozen_evaluation.py test
"""
    command=f"""set -eu
mkdir -p {work}
cd {work}
tar -xf -
cat > snapshot.sh <<'SNAPSHOT'
{stage_one}
SNAPSHOT
cat > run-ablation.sh <<'RUN'
{common}
{stage}
for seed in 13 14 15; do
 if [ ! -s "seed$seed/{group}_receipt.txt" ]; then
  CLOUDSEN_SEED="$seed" "$py" -u external_pilot.py {group}
 fi
done
echo ABLATION_TRAINING_DONE {group}
{finish}
RUN
if ! tmux has-session -t {session} 2>/dev/null; then
 tmux new-session -d -s {session} 'bash run-ablation.sh > ablation.log 2>&1'
fi
tmux ls
tail -5 ablation.log
"""
    for _ in range(3):
        try:
            print(i+1,hosts.ssh(i,command,payload.getvalue()).decode(),flush=True)
            return True
        except Exception as e:
            print(i+1,getattr(e,"stdout",b"").decode(),getattr(e,"stderr",b"").decode(),flush=True)
    return False

if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        if not all(list(pool.map(launch,(0,1)))):
            raise SystemExit(1)
