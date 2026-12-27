import json, sys
import launch_g4 as l
from pathlib import Path
l.HOSTS[1][:0]=["-o","ProxyJump=none"]
idx=int(sys.argv[1])
if idx==2:
 l.HOSTS[2][:0]=["-o","HostName="+sys.argv[2],"-o","HostKeyAlias=184.73.81.241"]
 py,utae,cache=sys.argv[3:6]
 folds=(3,5)
else:
 py,utae,cache=l.PYTHONS[1],l.UTAE[1],l.EXISTING[1]
 folds=(2,4)
files={}
for fold in folds:
 p=l.sources(fold)
 s=p.pop(l.ENTRY).decode().replace('choices=("DualSup", "CACstar")','choices=("A",)').replace('stage="G4"','stage="clean-only-A"').replace('mean of clean and cloud validation crop mIoU','clean validation crop mIoU only').replace('(metrics["clean"]["miou"] + metrics["cloud"]["miou"]) / 2','metrics["clean"]["miou"]').replace('G4_', 'A_').replace('Patches(training)', 'CleanPatches(training)')
 s=s.replace('def data_splits(args):','class CleanPatches(Patches):\n    def __getitem__(self, index):\n        return self.data.read(index, clean_only=True)\n\n\ndef data_splits(args):')
 s=s.replace('paired[2]','paired[-1]').replace('loss = losses(model, positions, args.group, paired, args)','loss = masked_cross_entropy(model(paired[0], batch_positions=positions), paired[1], paired[1] != 0)').replace('build, losses, sha','build, masked_cross_entropy, sha')
 p["train_a.py"]=s.encode()
 p["train_fold1_smoke.py"]=p["train_fold1_smoke.py"].replace(b'def read(self, index):',b'def read(self, index, clean_only=False):').replace(b'for name in ("clean", "cloud"):',b'for name in (("clean",) if clean_only else ("clean", "cloud")):')
 for name,data in p.items():
  if name.endswith(".py"): compile(data,name,"exec")
  files[f"fold{fold}/{name}"]=data
 files[f"fold{fold}/backup-plan.json"]=json.dumps({"prefix":f"s3://paper1-forty-20261125-7a4c/pastis/fold1-supplement-20261215/fold{fold}"}).encode()
root="$HOME/pastis-clean-a-extra-20261215"
files["run.sh"]=f'''set -Eeuo pipefail
umask 077
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
trap 'echo "EXTRA_FAILED line=$LINENO"' ERR
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 AWS_PAGER=""
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
python="{py}"
utae="{utae}"
cache="{cache}"
test "$(git -C "$utae" rev-parse HEAD)" = 987874e27a98bb399277f2d55eb010744d26f881
"$python" -c 'import torch; assert torch.cuda.is_available()'
for fold in {" ".join(map(str,folds))}; do
 cd "{root}/fold$fold"
 if [[ ! -s A/receipt.json ]]; then
  echo "A_STAGE fold=$fold"
  "$python" stage_g4.py "$fold" "$cache" "$cache"
  "$python" train_a.py --stage0 "$PWD" --utae "$utae" --output A --group A --backup-plan backup-plan.json
 fi
done
'''.encode()
cmd=f'umask 077; mkdir -p "{root}"; cd "{root}"; tar xzf - && {{ tmux has-session -t =pastis-clean-a-extra 2>/dev/null || tmux new-session -d -s pastis-clean-a-extra "cd {root}; bash run.sh >> run.log 2>&1"; }}; tmux ls'
print(l.checked(l.ssh(idx,cmd,l.archive(files)),"start supplement").decode())
