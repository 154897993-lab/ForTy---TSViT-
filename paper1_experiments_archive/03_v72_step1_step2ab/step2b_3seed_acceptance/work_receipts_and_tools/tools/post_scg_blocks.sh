#!/bin/bash
# Wait for the SCG block job, verify all six outputs, rebuild the A/CAC
# acceptance package (06 + 07), and create tarballs for download.
set -euo pipefail

OPS=/home/ubuntu/paper1-v72/step2b_ops
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
LOG="$OPS/post_scg_blocks.log"
: > "$LOG"
exec >>"$LOG" 2>&1
trap 'echo "POST_FAILED $(date -u +%FT%TZ) line=$LINENO status=$?"' ERR

echo "POST_START $(date -u +%FT%TZ)"
DEADLINE=$(( $(date +%s) + 12*3600 ))
while ! grep -q '^ALL_DONE ' "$OPS/scg_blocks_driver.log"; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "POST_FAILED timeout waiting for ALL_DONE"
    exit 3
  fi
  sleep 30
done
echo "ALL_DONE_SEEN $(date -u +%FT%TZ)"

cd "$OPS"
"$PY" - <<'PY'
import json
from pathlib import Path

specs = [
    ("20261113", "A", "step2a_seed20261113"),
    ("20261113", "CAC", "step2a_seed20261113"),
    ("20261114", "A", "step2b_seed20261114"),
    ("20261114", "CAC", "step2b_seed20261114"),
    ("20261115", "A", "step2b_seed20261115"),
    ("20261115", "CAC", "step2b_seed20261115"),
]
ok = True
for seed, group, root in specs:
    d = Path("/home/ubuntu/paper1-v72") / root / "eval" / "SCG_blocks" / group
    csvp, jsonp = d / "scg_block_summary.csv", d / "scg_interface_check.json"
    if not csvp.is_file() or csvp.stat().st_size == 0 or not jsonp.is_file():
        print("MISSING", seed, group, csvp, jsonp)
        ok = False
        continue
    payload = json.loads(jsonp.read_text(encoding="utf8"))
    match = payload.get("reference_scg_metrics_match") is True
    blocks = int(payload.get("block_count", 0))
    print("CHECK", seed, group, "metrics_match", match, "blocks", blocks)
    ok = ok and match and blocks > 0
if not ok:
    raise SystemExit("SCG block verification failed")
PY

"$PY" build_ac_acceptance.py | tee "$OPS/post_scg_blocks_build.json"
tar -czf AC_3seed_acceptance_20261202.tar.gz AC_3seed_acceptance_20261202
sha256sum AC_3seed_acceptance_20261202.tar.gz > AC_3seed_acceptance_20261202.tar.gz.sha256

cd /home/ubuntu/paper1-v72
tar -czf "$OPS/SCG_blocks_raw.tar.gz" \
  step2a_seed20261113/eval/SCG_blocks \
  step2b_seed20261114/eval/SCG_blocks \
  step2b_seed20261115/eval/SCG_blocks
sha256sum "$OPS/SCG_blocks_raw.tar.gz" > "$OPS/SCG_blocks_raw.tar.gz.sha256"
echo "PULL_READY $(date -u +%FT%TZ)"
