"""Start each control only after the local main external test finishes."""
import hashlib
import io
import tarfile
from pathlib import Path
import launch_flair_long100 as runner

assert hashlib.sha256(runner.payload).hexdigest()=="bfe2557435e3d6731258c6930e44111afe78f90a73907d23766e9ded1c4e917d"
src=runner.payload.replace(b'("A","DualSup","CACstar")',b'("ACloudAug","CACNoKL")')
assert src!=runner.payload
Path("flair_controls.py").write_bytes(src)
shell=r"""set -euo pipefail
cd /opt/dlami/nvme/flair-hub-main-v1
tar xzf -
sha256sum -c <<'CHECK'
DIGEST  flair_controls.py
63b3b9d6c2dbeaa76d9c76b2a2c63dd523054fdb3f9d2f835a8e9ed09c44570e  flair_formal_train.py
19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da  cloud_haze_v2.py
cf5bcd0efb94941d60739dfb4e82d057f45902fe3119e2b85571d9b34b2b6e78  external_pilot.py
953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808  formal_manifest.json
CHECK
cat > run-controls.sh <<'SH'
set -euo pipefail
group=METHOD
echo WAIT_MAIN_TEST "$group"
until grep -qx TEST_QUEUE_DONE test100.log; do sleep 5; done
exec 9>"$HOME/.pastis-gpu.lock"
flock 9
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch; assert torch.cuda.is_available()'; then break; fi
done
for seed in 13 14 15; do
 for stage in train test; do
  script=flair_controls.py
  receipt="long100_v1/$group/seed$seed/valid_receipt.txt"
  if [ "$stage" = test ]; then
   script=test_flair_long100.py
   receipt="long100_test/$group/seed$seed/test_receipt.txt"
  fi
  for attempt in 1 2 3 4; do
   if [ -s "$receipt" ] && aws s3 cp "$(awk 'NR==1 {print $2}' "$receipt" | sed 's|/[^/]*$||')/$(basename "$receipt")" - --only-show-errors | cmp - "$receipt"; then break; fi
   if "$py" -u "$script" "$group" "$seed"; then break; fi
   sleep 15
  done
  test -s "$receipt"
 done
done
echo CONTROLS_DONE "$group"
SH
bash -n run-controls.sh
if ! tmux has-session -t controls100 2>/dev/null; then
 tmux new-session -d -s controls100 'bash run-controls.sh >> controls100.log 2>&1'
fi
tmux ls
"""
def deploy(i):
    payload=io.BytesIO()
    with tarfile.open(fileobj=payload,mode="w:gz") as t:
        t.add("flair_controls.py")
    cmd=shell.replace("METHOD",["ACloudAug","CACNoKL"][i]).replace("DIGEST",hashlib.sha256(src).hexdigest())
    for _ in range(5):
        try:
            print(i,runner.hosts.ssh(i,cmd,payload.getvalue()).decode(),flush=True)
            return True
        except Exception as e: print(i,getattr(e,"stderr",str(e)))
    return False

if __name__=="__main__":
    with runner.concurrent.futures.ThreadPoolExecutor(2) as p:
        assert all(list(p.map(deploy,[0,1])))
