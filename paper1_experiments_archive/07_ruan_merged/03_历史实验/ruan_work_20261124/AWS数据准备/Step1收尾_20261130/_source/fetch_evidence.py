from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
SSH = ["ssh", "-F", "C:/Users/86187/.ssh/config", "-o", "HostName=35.86.179.58",
       "-o", "HostKeyAlias=ec2-35-85-227-32.us-west-2.compute.amazonaws.com",
       "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8",
       "paper1-forty-cpu-pilot"]
BUCKET = "s3://paper1-forty-20261125-7a4c/forty_v1/v72-staging-20261130/manifests"
MANIFESTS = ["train_manifest.csv", "validation_manifest.csv", "train_20k_DRAFT.csv",
             "val_2000_DRAFT.csv", "train_3k_DRAFT.csv", "norm_stats_train160k_staging.json",
             "staging_acceptance.json"]


def invoke(command):
    return subprocess.check_output(SSH + [command], timeout=30)


def fetch(name):
    url = invoke(f"$HOME/.local/bin/aws s3 presign {BUCKET}/{name} --region us-west-2 --expires-in 300").decode().strip()
    try:
        with urllib.request.urlopen(url, timeout=35) as response:
            return name, response.read()
    except (OSError, ValueError) as error:
        raise RuntimeError(f"{name}: {type(error).__name__} HTTP {getattr(error, 'code', '')}") from None


if __name__ == "__main__":
    archive = ROOT / "cpu-evidence-from-s3.tgz"
    with ThreadPoolExecutor(max_workers=4) as pool, tarfile.open(archive, "w:gz") as tar:
        files = list(pool.map(fetch, MANIFESTS))
        for name in ("archive_report.json", "maja_probe_patch10000.json"):
            files.append((name, invoke(f"cat /mnt/forty-data/pastis-v72/{name}")))
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            print(name, info.size)
