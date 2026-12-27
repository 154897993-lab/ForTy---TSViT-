#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 7>seven/opt.lock
flock -n 7 || exit 1
i=0
while [ ! -f PAUSE_SEVEN ];do
 folder=$(printf 'opt/%04d' "$i")
 mkdir -p "$folder"
 if ! grep -q '^S3_VERIFIED ' "$folder/log" 2>/dev/null;then
  .venv/bin/python -u opt_eval.py "$i" >>"$folder/log" 2>&1
  grep -q '^S3_VERIFIED ' "$folder/log"
 fi
 i=$((i+1))
done
