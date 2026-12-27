"""Upload PASTIS checkpoints through scoped S3 URLs and verify their contents."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def backup(plan_path, key, path):
    instruction = json.loads(plan_path.read_text(encoding="utf-8"))[key]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    for attempt in range(5):
        try:
            upload = urllib.request.Request(instruction["put"], data=data, method="PUT")
            with urllib.request.urlopen(upload, timeout=60) as response:
                if response.status != 200:
                    raise RuntimeError("S3 did not accept the upload")
            with urllib.request.urlopen(instruction["get"], timeout=60) as response:
                readback = hashlib.file_digest(response, "sha256").hexdigest()
            if readback != digest:
                raise RuntimeError("S3 readback SHA-256 mismatch")
            print(f"S3_CHECKPOINT_VERIFIED {key} {digest}", flush=True)
            return
        except (OSError, RuntimeError) as error:
            status = f" HTTP {error.code}" if isinstance(error, urllib.error.HTTPError) else ""
            if attempt == 4:
                raise RuntimeError(f"S3 verification failed for {key}: {type(error).__name__}{status}") from None
            time.sleep(2 ** attempt)


def preflight(plan_path):
    canary = plan_path.parent / "s3-ready-check"
    canary.write_bytes(b"PASTIS G3 backup round-trip check\n")
    backup(plan_path, "backup_preflight.txt", canary)
    canary.unlink()


if __name__ == "__main__":
    import sys
    preflight(Path(sys.argv[1]))
