#!/usr/bin/env bash
# Local background monitor: wait for the remote post-processing to finish,
# then download and verify the final A/CAC acceptance package.
set -u

LOCAL="/d/zzzzz/Chong/第二周/交付物_高辉/验证/v72_step2B_20261202"
OUT="$LOCAL/downloads"
LOG="$LOCAL/pull_scg_blocks.log"
mkdir -p "$OUT"
: > "$LOG"
exec >>"$LOG" 2>&1

echo "PULL_MONITOR_START $(date -u +%FT%TZ)"
REMOTE=ubuntu@184.73.81.241
KEY="$HOME/.ssh/forest-key.pem"
SSH_OPTS=(-i "$KEY" -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
DEADLINE=$(( $(date +%s) + 30*3600 ))

while true; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "PULL_TIMEOUT"
    exit 3
  fi
  STATUS=$(ssh "${SSH_OPTS[@]}" "$REMOTE" "tail -n 8 /home/ubuntu/paper1-v72/step2b_ops/post_scg_blocks.log 2>/dev/null; echo ---chain---; tail -n 8 /home/ubuntu/paper1-v72/step2b_ops/wait_ruan_then_scg.log 2>/dev/null" 2>/dev/null) || {
    echo "SSH_FAIL $(date -u +%FT%TZ)"
    sleep 300
    continue
  }
  if echo "$STATUS" | grep -q "PULL_READY"; then
    break
  fi
  if echo "$STATUS" | grep -q "POST_FAILED"; then
    echo "REMOTE_POST_FAILED"
    echo "$STATUS"
    exit 2
  fi
  if echo "$STATUS" | grep -q "CHAIN_FAILED"; then
    echo "REMOTE_CHAIN_FAILED"
    echo "$STATUS"
    exit 2
  fi
  sleep 300
done

echo "PULL_START $(date -u +%FT%TZ)"
for name in AC_3seed_acceptance_20261202.tar.gz AC_3seed_acceptance_20261202.tar.gz.sha256 \
            SCG_blocks_raw.tar.gz SCG_blocks_raw.tar.gz.sha256; do
  ok=0
  for attempt in 1 2 3; do
    if scp "${SSH_OPTS[@]}" "$REMOTE:/home/ubuntu/paper1-v72/step2b_ops/$name" "$OUT/"; then
      ok=1
      break
    fi
    echo "SCP_RETRY $name $attempt"
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "SCP_FAILED $name"
    exit 4
  fi
done
echo "DOWNLOAD_DONE $(date -u +%FT%TZ)"

python - "$OUT" <<'PY'
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

out = Path(sys.argv[1])
for name in ("AC_3seed_acceptance_20261202.tar.gz", "SCG_blocks_raw.tar.gz"):
    expected = (out / (name + ".sha256")).read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256((out / name).read_bytes()).hexdigest()
    print("TAR_SHA", name, "OK" if got == expected else "MISMATCH")
    if got != expected:
        raise SystemExit(1)

pkg = out / "AC_3seed_acceptance_20261202"
if pkg.exists():
    shutil.rmtree(pkg)
with tarfile.open(out / "AC_3seed_acceptance_20261202.tar.gz", "r:gz") as tf:
    tf.extractall(out)
print("PACKAGE_EXTRACTED", pkg)

bad = []
for line in (pkg / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, rel = line.split("  ", 1)
    got = hashlib.sha256((pkg / rel).read_bytes()).hexdigest()
    if got != expected:
        bad.append(rel)
if bad:
    print("PACKAGE_SHA_MISMATCH", bad)
    raise SystemExit(1)
print("PACKAGE_SHA_OK")

status = json.loads((pkg / "06_SCG块级" / "_status.json").read_text(encoding="utf-8"))
print("SCG_BLOCK_STATUS", status)
if len(status) != 6 or not all(v == "included" for v in status.values()):
    raise SystemExit("SCG block status incomplete")

ar = json.loads((pkg / "07_A+R接口" / "ar_interface_check.json").read_text(encoding="utf-8"))
print("AR_INTERFACE_ALL_PASSED", ar.get("all_passed"))
if ar.get("all_passed") is not True:
    raise SystemExit("A+R interface check failed")

print("PULL_DONE")
PY
echo "PULL_DONE $(date -u +%FT%TZ)"
