import launch_a_clear_single as a,launch_g4 as l,hashlib,json,zipfile
from pathlib import Path
l.HOSTS[2]=["-F","NUL","-o",f"UserKnownHostsFile={l.HOME}/.ssh/paper1-ondemand-08783d0a-known_hosts","-i",str(l.HOME/".ssh/paper1-v72-east-forest-key.pem"),"ubuntu@34.236.155.221"]
files=a.sources()
s=files.pop("infer.py").decode().replace("import argparse","import argparse\nimport os")
s=s.replace('with zipfile.ZipFile(S3Seekable(client, ARCHIVE_BYTES, audit["source_etag"])) as archive:', 'with zipfile.ZipFile(os.environ.get("PASTIS_RAW_LOCAL") or S3Seekable(client, ARCHIVE_BYTES, audit["source_etag"])) as archive:')
compile(s,"infer_fast.py","exec")
files["infer_fast.py"]=s.encode()
with zipfile.ZipFile(next(a.DELIVERY.glob("*纯晴空A组_五折结果与回执.zip"))) as z:
 for f in range(2,6):
  raw=z.read(f"fold{f}/A_test.json")
  assert hashlib.sha256(raw).hexdigest()==z.read(f"fold{f}/A_test.sha256.txt").decode().split()[0]
  files[f"fold{f}/baseline.json"]=raw
  lines=(l.DATA/f"fold{(f+1)%5+1}_train.csv").read_bytes().splitlines(keepends=True)
  group=str((f+3)%5+1).encode()
  candidates=[(l.DATA/f"fold{k}_train.csv").read_bytes().splitlines(keepends=True) for k in range(1,6)]
  for lines in candidates:
   manifest=lines[0]+b"".join(line for line in lines[1:] if line.split(b",")[1]==group)
   if hashlib.sha256(manifest).hexdigest()==json.loads(raw)["test_manifest_sha256"]: break
  else: raise ValueError(f)
  files[f"sealed/fold{f}_test.csv"]=manifest
  for name in (f"fold{f}_train.csv",f"fold{f}_val.csv",f"fold{f}_norm_stats.json"):
   files[f"metadata/{name}"]=(l.DATA/name).read_bytes()
files["run_remaining.sh"]=b'''set -Eeuo pipefail
umask 077
cd ~/pastis-a-clear-single-20261215
export AWS_PAGER="" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base="$PWD"
py="$base/.venv/bin/python"
s3=s3://paper1-forty-20261125-7a4c/pastis
exec 9>"$HOME/.pastis-gpu.lock"
flock -n 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
chmod a-w sealed/fold{2,3,4,5}_test.csv
stage() {
 f=$1
 "$py" stage_test.py "$f" "$base/cache" "$base/cache"
 aws s3 cp "$s3/fold1-supplement-20261215/fold$f/A/best.pt" "fold$f/best.pt" --only-show-errors
}
download_raw() {
 uri="$s3/v72-staging-20261130/PASTIS.zip"
 if [[ ! -s PASTIS.raw.ready ]]; then
  "$py" -c 'import boto3,json;s=boto3.client("s3"); h=s.head_object(Bucket="paper1-forty-20261125-7a4c",Key="pastis/v72-staging-20261130/PASTIS.zip"); assert h["ETag"]==json.load(open("cloud_cover_proxy_audit.json"))["source_etag"]; assert h["ContentLength"]==28760245504'
  aws s3 cp "$uri" PASTIS.raw.part --only-show-errors --checksum-mode ENABLED
  test "$(stat -c %s PASTIS.raw.part)" = 28760245504
  "$py" -c 'import boto3,json;h=boto3.client("s3").head_object(Bucket="paper1-forty-20261125-7a4c",Key="pastis/v72-staging-20261130/PASTIS.zip"); assert h["ETag"]==json.load(open("cloud_cover_proxy_audit.json"))["source_etag"]'
  mv PASTIS.raw.part PASTIS.raw.zip
  touch PASTIS.raw.ready
 fi
 echo RAW_ARCHIVE_LOCAL_READY
}
download_raw > archive.log 2>&1 &
rawpid=$!
stage 2 > stage2.log 2>&1 &
stagepid=$!
wait "$stagepid"
for f in 2 3 4 5; do
 if [[ "$f" -lt 5 ]]; then
  n=$((f+1)); (cd "$base"; stage "$n") > "$base/stage$n.log" 2>&1 &
  stagepid=$!
 fi
 cd "$base/fold$f"
 if [[ ! -s single_day_result.sha256.txt ]]; then
  if [[ ! -s single_day_result.json ]]; then
   if [[ -f "$base/PASTIS.raw.ready" ]]; then export PASTIS_RAW_LOCAL="$base/PASTIS.raw.zip"; fi
   for n in cloud_cover_proxy.csv cloud_cover_proxy_audit.json; do ln -sf "$base/$n" "$n"; done
   echo "FOLD $f CLEAR_SINGLE START"
   "$py" "$base/infer_fast.py" --fold "$f" --stage "$base" --sealed "$base/sealed" --utae "$base/utae"
  fi
  uri="$s3/a-clear-single-20261215/fold$f/single_day_result.json"
  aws s3 cp single_day_result.json "$uri" --only-show-errors
  sha=$(sha256sum single_day_result.json | cut -d ' ' -f1)
  test "$sha" = "$(aws s3 cp "$uri" - --only-show-errors | sha256sum | cut -d ' ' -f1)"
  echo "$sha  $uri" > single_day_result.sha256.txt.tmp
  aws s3 cp single_day_result.sha256.txt.tmp "$uri.sha256.txt" --only-show-errors
  mv single_day_result.sha256.txt.tmp single_day_result.sha256.txt
  echo "FOLD $f S3 VERIFIED $sha"
 fi
 if [[ "$f" -lt 5 ]]; then wait "$stagepid"; fi
done
echo FIVE_FOLDS_READY
'''
cmd='cd ~/pastis-a-clear-single-20261215 && tar xzf - && bash -n run_remaining.sh && { tmux has-session -t =pastis-a-clear-remaining 2>/dev/null || tmux new-session -d -s pastis-a-clear-remaining "cd ~/pastis-a-clear-single-20261215; bash run_remaining.sh >> remaining.log 2>&1"; }; tmux ls'
print(l.checked(l.ssh(2,cmd,l.archive(files)),"start remaining folds").decode())
