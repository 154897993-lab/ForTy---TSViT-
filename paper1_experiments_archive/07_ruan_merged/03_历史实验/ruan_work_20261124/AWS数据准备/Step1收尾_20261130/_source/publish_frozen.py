from base64 import b64encode
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from fetch_evidence import SSH

OUTPUT = Path(__file__).resolve().parents[1] / "交付"
BUCKET = "paper1-forty-20261125-7a4c"
PREFIX = "forty_v1/v72-step2-data-20261130/manifests/"
CPU_SOURCE = "/mnt/forty-data/v72-forty-finalize/"
FILES = {
    "train_20k.csv": CPU_SOURCE + "train_20k_DRAFT.csv",
    "val_2000.csv": CPU_SOURCE + "val_2000_DRAFT.csv",
    "norm_stats.json": CPU_SOURCE + "norm_stats_train160k_staging.json",
    "dataset_manifest.json": None,
}
AWS = '$HOME/.local/bin/aws s3api'


def main():
    receipts = {}
    for name, source in FILES.items():
        data = (OUTPUT / name).read_bytes()
        checksum = b64encode(hashlib.sha256(data).digest()).decode()
        key = PREFIX + name
        if source is None:
            encoded = b64encode(data).decode()
            setup = 'body=$(mktemp); trap \'rm -f "$body"\' EXIT; '
            setup += f'printf %s {shlex.quote(encoded)} | base64 -d > "$body"; '
        else:
            setup = f"body={shlex.quote(source)}; "
        params = f"--bucket {BUCKET} --key {key} --region us-west-2 --no-cli-pager"
        cmd = setup + f"""if ! output=$({AWS} put-object {params} --body "$body" --if-none-match '*' --checksum-sha256 {checksum} 2>&1); then
            case "$output" in *PreconditionFailed*) ;; *) printf '%s\n' "$output" >&2; exit 1;; esac
        fi
        {AWS} head-object {params} --checksum-mode ENABLED --query '{{bytes:ContentLength,checksum:ChecksumSHA256,version:VersionId}}'"""
        output = subprocess.check_output(SSH + [cmd], timeout=45)
        head = json.loads(output)
        assert head["bytes"] == len(data) and head["checksum"] == checksum
        receipts[name] = {"uri": f"s3://{BUCKET}/{key}", "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest(), "version": head["version"]}
        print(name, head["bytes"], flush=True)
    (OUTPUT / "S3发布回执.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
