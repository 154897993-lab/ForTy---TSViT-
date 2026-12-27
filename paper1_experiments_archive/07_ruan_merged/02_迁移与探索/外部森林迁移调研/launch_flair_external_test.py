import io,tarfile
from pathlib import Path
import launch_flair_long100 as m
bundle=io.BytesIO()
with tarfile.open(fileobj=bundle,mode="w:gz") as t:
 for name in ("test_flair_long100.py","test_score_helpers.py","collect_flair_external_test.py"):
  t.add(name)
cmd=r"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
tar xzf -
python3 -m py_compile test_flair_long100.py test_score_helpers.py collect_flair_external_test.py
cat > long100-test-queue.sh <<'SH'
set -eu
export AWS_PAGER=""
prefix=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/long100-v1/953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808/summary
echo WAITING_FOR_VERIFIED_VALIDATION_SUMMARY
until aws s3api head-object --bucket paper1-forty-20261125-7a4c --key "${prefix#s3://paper1-forty-20261125-7a4c/}/FLAIR_long100_3seeds.zip" >/dev/null 2>&1; do sleep 30; done
exec 9>"$HOME/.pastis-gpu.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch; assert torch.cuda.is_available()'; then break; fi
done
for item in JOBS; do
 group=${item%:*}
 seed=${item#*:}
 receipt=long100_test/$group/seed$seed/test_receipt.txt
 for attempt in 1 2 3; do
  if [ -s "$receipt" ]; then break; fi
  if "$py" -u test_flair_long100.py "$group" "$seed"; then break; fi
  sleep 15
 done
 test -s "$receipt"
done
echo TEST_QUEUE_DONE
SH
if ! tmux has-session -t flair-test100 2>/dev/null; then
 tmux new-session -d -s flair-test100 'bash long100-test-queue.sh > test100.log 2>&1'
fi
if [ SIDE = 0 ] && ! tmux has-session -t collect-test100 2>/dev/null; then
 tmux new-session -d -s collect-test100 'python3 -u collect_flair_external_test.py > collect-test100.log 2>&1'
fi
tmux ls
tail -2 test100.log
"""
def start(i):
 jobs=("A:13 A:14 DualSup:13 DualSup:14 CACstar:14","A:15 DualSup:15 CACstar:13 CACstar:15")[i]
 for _ in range(5):
  try:
   print(i,m.hosts.ssh(i,cmd.replace("JOBS",jobs).replace("SIDE",str(i)),bundle.getvalue()).decode(),flush=True)
   return True
  except Exception as e: print(i,getattr(e,"stderr",str(e)),flush=True)
 return False
with m.concurrent.futures.ThreadPoolExecutor(2) as pool: assert all(list(pool.map(start,[0,1])))
