#!/usr/bin/env bash
set -euo pipefail

mount=/mnt/forty-data
work="$mount/pastis-v72"
source=https://zenodo.org/records/5012942/files/PASTIS.zip
bucket=paper1-forty-20261125-7a4c
prefix=pastis/v72-staging-20261130
aws="$HOME/.local/bin/aws"
stage="$mount/pilot-run-20261127-ICPw5mF5"
export AWS_PAGER=""

mountpoint -q "$mount"
mkdir -p "$work"
exec 9>"$work/lock"
flock -n 9
cd "$work"
echo "PASTIS download started $(date -u +%FT%TZ)"
if [[ ! -f PASTIS.zip ]]; then
    curl -fL --connect-timeout 20 --retry 6 --retry-delay 8 --continue-at - \
        -o PASTIS.zip.part "$source"
    mv PASTIS.zip.part PASTIS.zip
fi
echo "cfc441bf18137ff0bbf4fad58828fb98  PASTIS.zip" | md5sum -c -
[[ "$(stat -c '%s' PASTIS.zip)" == 28760245504 ]]
"$stage/venv/bin/python" - <<'PY'
from collections import Counter
import io
import json
from pathlib import Path
import zipfile

import numpy as np

with zipfile.ZipFile("PASTIS.zip") as z:
    metadata = next(n for n in z.namelist() if n.endswith("/metadata.geojson") or n == "metadata.geojson")
    raw = z.read(metadata)
    features = json.loads(raw)["features"]
    properties = [r["properties"] for r in features]
    folds = Counter(int(r["Fold"]) for r in properties)
    assert len(properties) == 2433 and set(folds) == set(range(1, 6))
    assert len({r["ID_PATCH"] for r in properties}) == len(properties)
    assert all(r.get("dates-S2") for r in properties)
    example = next(n for n in z.namelist() if "/S2_" in n and n.endswith(".npy"))
    array = np.load(io.BytesIO(z.read(example)), allow_pickle=False)
    assert array.ndim == 4 and array.shape[1:] == (10, 128, 128)
    Path("metadata.geojson").write_bytes(raw)
    Path("archive_report.json").write_text(json.dumps(dict(
        status="official_optical_archive_verified", patches=len(properties), folds=dict(folds),
        sample=dict(member=example, shape=list(array.shape), dtype=str(array.dtype)),
        maja_masks_matched=False, source="https://zenodo.org/records/5012942",
        source_bytes=28760245504, source_md5="cfc441bf18137ff0bbf4fad58828fb98",
    ), indent=2) + "\n")
PY
"$aws" s3 cp PASTIS.zip "s3://$bucket/$prefix/PASTIS.zip" --only-show-errors --checksum-algorithm SHA256
size=$("$aws" s3api head-object --bucket "$bucket" --key "$prefix/PASTIS.zip" --query ContentLength --output text)
[[ "$size" == 28760245504 ]]
"$aws" s3 cp metadata.geojson "s3://$bucket/$prefix/metadata.geojson" --only-show-errors --checksum-algorithm SHA256
"$aws" s3 cp archive_report.json "s3://$bucket/$prefix/archive_report.json" --only-show-errors --checksum-algorithm SHA256
cat archive_report.json
echo "PASTIS upload verified $(date -u +%FT%TZ)"
