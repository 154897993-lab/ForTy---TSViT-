#!/usr/bin/env bash
# List unacknowledged ready packets as "<seq> <sha256>" lines (no secrets).
set -euo pipefail
RUN_ID="${1:?Usage: list_ready.sh RUN_ID}"
R="${P012_R:-/opt/dlami/nvme/p012_00109}"
remote="$R/runs/$RUN_ID"
cd "$remote/outbox"
for f in *.ready; do
  [ -f "$f" ] || continue
  n="${f%.ready}"
  if [ -f "../ack/$n" ] && cmp -s "$f" "../ack/$n"; then
    continue
  fi
  printf '%s %s\n' "$n" "$(cat "$f")"
done
