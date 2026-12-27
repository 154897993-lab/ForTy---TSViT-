"""Publish verified FLAIR-HUB per-domain observation manifests as preprocessing finishes."""
from pathlib import Path
import hashlib
import subprocess
import sys
import time

side=sys.argv[1]
prefix=f"s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/manifests/gpu{side}"
pending=Path("prepared")
receipt=Path("manifest_s3_receipts.txt")
published=set()
if receipt.exists():
    published={line.split()[-1].rsplit("/",1)[-1] for line in receipt.read_text().splitlines()}
while True:
    for path in sorted(pending.glob("*_observations.csv")):
        if path.name in published:
            continue
        url=f"{prefix}/{path.name}"
        try:
            subprocess.run(["aws","s3","cp",str(path),url,"--only-show-errors","--checksum-algorithm","SHA256"],check=True)
            saved=subprocess.check_output(["aws","s3","cp",url,"-","--only-show-errors"])
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert hashlib.sha256(saved).hexdigest()==digest
        except (subprocess.CalledProcessError,AssertionError) as error:
            print("MANIFEST_RETRY",path,error,flush=True)
            continue
        print("MANIFEST_S3_VERIFIED",path.name,digest,flush=True)
        with receipt.open("a") as stream:
            stream.write(f"{digest}  {url}\n")
        published.add(path.name)
    log=Path("prepare-resume.log")
    if log.exists() and "ALL_ASSIGNED_DOMAINS_PREPARED" in log.read_text(errors="replace") and len(published)==len(list(pending.glob("*_observations.csv"))):
        url=f"{prefix}/{receipt.name}"
        subprocess.run(["aws","s3","cp",str(receipt),url,"--only-show-errors"],check=True)
        break
    time.sleep(15)
