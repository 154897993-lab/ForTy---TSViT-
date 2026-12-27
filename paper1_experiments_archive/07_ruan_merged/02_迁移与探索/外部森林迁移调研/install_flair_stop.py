"""Stop only the assigned Oregon machines after their outputs are safely archived."""
import launch_flair_long100 as launch

script=r"""#!/usr/bin/env bash
set -euo pipefail
cd /opt/dlami/nvme/flair-hub-main-v1
instance=INSTANCE
group=METHOD
test "$(cat /var/lib/cloud/data/instance-id)" = "$instance"
until grep -qx "CONTROLS_DONE $group" controls100.log && grep -qx TEST_QUEUE_DONE test100.log; do sleep 15; done
echo LOCAL_JOBS_COMPLETE
prefix=s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/long100-v1/953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808
verify_local(){
 for file in long100_v1/*/seed*/valid_receipt.txt long100_test/*/seed*/test_receipt.txt; do
   path=${file#*/}
   key=${path%/*}
   if [[ $file == long100_test/* ]]; then key=$key/external-test; fi
   aws s3 cp "$prefix/$key/${path##*/}" - --only-show-errors | cmp - "$file" || return 1
 done
}
until verify_local; do sleep 20; done
echo RECEIPTS_CONFIRMED
if [ "$group" = ACloudAug ]; then
 until grep -q '^ZIP_VERIFIED .*FLAIR_5methods_regions.zip$' region100.log && grep -q '^ZIP_VERIFIED' collect-test100.log && grep -q '^ZIP_VERIFIED' collect100.log; do sleep 10; done
 echo ALL_PACKAGES_CONFIRMED
 for i in {1..18}; do
  if [ -f region100_download_verified ]; then break; fi
  sleep 10
 done
fi
exec 9>"$HOME/.pastis-gpu.lock"
flock 9
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
test "$(cat /var/lib/cloud/data/instance-id)" = "$instance"
date -u
sync
aws ec2 stop-instances --region us-west-2 --instance-ids "$instance"
"""
def install(i):
    instance=["i-035f2e175a56f2cb4","i-0752e96095b15c3ef"][i]
    payload=script.replace("INSTANCE",instance).replace("METHOD",["ACloudAug","CACNoKL"][i])
    cmd="""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
cat > stop-after-controls.sh
bash -n stop-after-controls.sh
if ! tmux has-session -t stop-controls 2>/dev/null; then
 tmux new-session -d -s stop-controls 'bash stop-after-controls.sh > stop-controls.log 2>&1'
fi
tmux list-panes -t stop-controls -F '#{pane_current_command}'
head -5 stop-after-controls.sh"""
    for _ in range(4):
        try:
            print(i,launch.hosts.ssh(i,cmd,payload.encode()).decode())
            return True
        except Exception as exc:print(i,type(exc).__name__)
    return False
with launch.concurrent.futures.ThreadPoolExecutor(2) as pool:
    assert all(list(pool.map(install,[0,1])))
