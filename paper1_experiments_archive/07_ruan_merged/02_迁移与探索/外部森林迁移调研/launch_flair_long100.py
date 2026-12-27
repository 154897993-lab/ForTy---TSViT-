from pathlib import Path
import sys,concurrent.futures,hashlib
sys.path.insert(0,str(next(Path("..").rglob("launch_finetune_remaining.py")).parent))
import launch_finetune_remaining as hosts
payload=Path("flair_long100.py").read_bytes()
command=r"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
tmp=$(mktemp)
cat > "$tmp"
echo 'HASH  '"$tmp" | sha256sum -c -
if tmux has-session -t flair-long100 2>/dev/null; then tmux ls; exit 0; fi
if test -f long100_original.py; then cmp "$tmp" long100_original.py; fi
cp "$tmp" flair_long100.py
echo '63b3b9d6c2dbeaa76d9c76b2a2c63dd523054fdb3f9d2f835a8e9ed09c44570e  flair_formal_train.py
19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da  cloud_haze_v2.py
cf5bcd0efb94941d60739dfb4e82d057f45902fe3119e2b85571d9b34b2b6e78  external_pilot.py' | sha256sum -c -
cat > long-queue.sh <<'SH'
set -eu
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch; assert torch.cuda.is_available()'; then break; fi
done
for item in JOBS; do
 group=${item%:*}
 seed=${item#*:}
 receipt=long100_v1/$group/seed$seed/valid_receipt.txt
 for attempt in 1 2 3; do
  if test -s "$receipt"; then break; fi
  if "$py" -u flair_long100.py "$group" "$seed"; then break; fi
  sleep 10
 done
 test -s "$receipt"
done
echo LONG_QUEUE_DONE
SH
if ! tmux has-session -t flair-long100 2>/dev/null; then tmux new-session -d -s flair-long100 'bash long-queue.sh >> long100.log 2>&1'; fi
tmux ls
"""
def start(i):
    jobs=["A:14 DualSup:14 CACstar:14","A:15 DualSup:15 CACstar:15"][i]
    if "--expand" not in sys.argv: jobs=["A:13 DualSup:13","CACstar:13"][i]
    for _ in range(3):
        try:
            print(i,hosts.ssh(i,command.replace("JOBS",jobs).replace("HASH",hashlib.sha256(payload).hexdigest()),payload).decode())
            return True
        except Exception as exc: print(i,getattr(exc,"stderr",str(exc)))
    return False
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(2) as pool: assert all(list(pool.map(start,[0,1])))



