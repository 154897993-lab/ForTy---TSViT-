from pathlib import Path
import io,json,re,sys,tarfile,zipfile
from concurrent.futures import ThreadPoolExecutor

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(next(root.rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts

folder=Path(__file__).resolve().parent
dev="/opt/dlami/nvme/external-forest-expanded-v1"
with zipfile.ZipFile(next(folder.glob("CloudSEN12_三种子*.zip"))) as z:
    paths=json.loads(z.read("data/manifest.json"))
rois="\n".join(sorted({re.search(r"ROI_\d+",p).group() for p in paths})).encode()+b"\n"
assert len(rois.splitlines())==108
engine=next(root.glob("*/AWS*/Step2A*/_source/cloud_haze_v2.py"))
payload=io.BytesIO()
with tarfile.open(fileobj=payload,mode="w") as tar:
    for p in (engine,folder/"external_pilot.py",folder/"frozen_evaluation.py"):
        tar.add(p,arcname=p.name)
    obj=tarfile.TarInfo("used-rois.txt")
    obj.size=len(rois)
    tar.addfile(obj,io.BytesIO(rois))

def launch(i):
    mode=("dev","test")[i]
    work=(dev,"/opt/dlami/nvme/external-forest-independent-v1")[i]
    setup=f"""set -eu
mkdir -p {work}
cd {work}
tar -xf -
if ! tmux has-session -t forest-eval-{mode} 2>/dev/null && ! grep -q EVALUATION_S3_VERIFIED eval-{mode}.log 2>/dev/null; then
  cat > eval-{mode}.sh <<'EOF'
set -euo pipefail
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
  if [ -x "$py" ] && "$py" -c 'import torch,numpy; assert torch.cuda.is_available()'; then
    exec "$py" -u frozen_evaluation.py {mode}
  fi
done
exit 2
EOF
  tmux new-session -d -s forest-eval-{mode} 'bash eval-{mode}.sh > eval-{mode}.log 2>&1'
fi
sleep 2
tail -10 eval-{mode}.log
tmux ls 2>/dev/null || true
"""
    for _ in range(4):
        try:
            print(i+1,hosts.ssh(i,setup,payload.getvalue()).decode(),flush=True)
            return True
        except Exception as e:
            print(i+1,getattr(e,"stdout",b"").decode(),getattr(e,"stderr",b"").decode(),flush=True)
    return False

if __name__=="__main__":
    with ThreadPoolExecutor(2) as pool:
        if not all(list(pool.map(launch,(0,1)))):
            raise SystemExit(1)
