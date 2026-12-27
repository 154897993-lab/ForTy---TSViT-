import io,sys,tarfile,hashlib,ipaddress,concurrent.futures
from pathlib import Path
import launch_flair_long100 as m
code=Path("flair_formal_train.py").read_text()
assert "loss=(loss+ce)*.5" in code and "loss=loss+.2*ce" in code
code=code.replace("loss=(loss+ce)*.5","loss=(loss+.5*ce)/1.5").replace("loss=loss+.2*ce","loss=loss+.1*ce")
Path("recovery_train.py").write_text(code,encoding="utf8")
items=["flair_formal_train.py","flair_long100.py","flair_formal_stage.py","external_pilot.py","flair_recovery.py","recovery_train.py"]
payload=io.BytesIO()
with tarfile.open(fileobj=payload,mode="w:gz") as t:
    for n in items:t.add(n)
    t.add("flair_main_frozen_candidates.json",arcname="formal_manifest.json")
    engine=next(Path("..").rglob("cloud_haze_v2.py"))
    assert hashlib.sha256(engine.read_bytes()).hexdigest().startswith("19b34161d244")
    t.add(engine,arcname="cloud_haze_v2.py")
cmd=r"""set -eu
test "$(cat /var/lib/cloud/data/instance-id)" = INSTANCE
mkdir -p "$HOME/flair-recovery-v1"
cd "$HOME/flair-recovery-v1"
tar xzf -
if tmux has-session -t recovery 2>/dev/null; then tail -4 run.log; exit; fi
cat > run.sh <<'SH'
set -euo pipefail
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for py in "$HOME"/paper1-forty*/.venv-exact/bin/python; do
 if [ -x "$py" ] && "$py" -c 'import torch; assert torch.cuda.is_available()'; then break; fi
done
for attempt in 1 2 3; do
 if "$py" -u flair_recovery.py JOBS; then
  tar czf results.tar.gz recovery/*/seed*/summary.json recovery/*/seed*/receipt.txt recovery/*/seed*/*.csv
  tag=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/clear-recovery-v1/INSTANCE.tar.gz
  aws s3 cp results.tar.gz "$tag" --only-show-errors --checksum-algorithm SHA256
  aws s3 cp "$tag" - --only-show-errors | cmp - results.tar.gz
  echo ALL_VERIFIED
  for tick in {1..24}; do
   if test -f received; then break; fi
   sleep 5
  done
  sync
  aws ec2 stop-instances --region us-west-2 --instance-ids INSTANCE
  exit 0
 fi
 sleep 10
done
exit 1
SH
bash -n run.sh
tmux new-session -d -s recovery 'bash run.sh > run.log 2>&1'
tmux ls
"""
def start(i):
    ip=str(ipaddress.ip_address(sys.argv[i+1]))
    m.hosts.HOSTS=tuple((str(ipaddress.ip_address(sys.argv[j+1])),*row[1:]) for j,row in enumerate(m.hosts.HOSTS))
    instance=["i-035f2e175a56f2cb4","i-0752e96095b15c3ef"][i]
    jobs=["CACstar:13 CACstar:14 CACstar:15 A:13 A:15","DualSup:13 DualSup:14 DualSup:15 A:14"][i]
    for _ in range(4):
        try:
            print(ip,m.hosts.ssh(i,cmd.replace("INSTANCE",instance).replace("JOBS",jobs),payload.getvalue()).decode(),flush=True)
            break
        except Exception as e:print(i,getattr(e,"stderr",str(e)),flush=True)
    else:
        return False
    import time, subprocess, urllib.request
    for attempt in range(180):
        try:
            status=m.hosts.ssh(i,"cd ~/flair-recovery-v1 && tail -2 run.log").decode()
            print(i,status,flush=True)
            if "ALL_VERIFIED" in status:
                key="s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/clear-recovery-v1/"+instance+".tar.gz"
                sha,url=m.hosts.ssh(i,f"cd ~/flair-recovery-v1 && sha256sum results.tar.gz && aws s3 presign {key} --region us-west-2 --expires-in 300").decode().splitlines()
                assert url.startswith("https://paper1-forty-20261125-7a4c.s3")
                with urllib.request.urlopen(url,timeout=45) as response: data=response.read()
                assert hashlib.sha256(data).hexdigest()==sha.split()[0]
                Path(instance+".tar.gz").write_bytes(data)
                m.hosts.ssh(i,"touch ~/flair-recovery-v1/received")
                return True
        except Exception as e:print(i,type(e).__name__,flush=True)
        time.sleep(12)
    return False
if len(sys.argv)==3:
    with concurrent.futures.ThreadPoolExecutor(2) as pool: assert all(list(pool.map(start,[0,1])))
