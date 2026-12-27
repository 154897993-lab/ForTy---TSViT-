"""Download only the three approved FLAIR-HUB modalities, with checksum verification."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

def fetch(row):
    path = Path("archives") / Path(row["archive"]).name
    path.parent.mkdir(exist_ok=True)
    size = int(row["bytes"])
    if path.exists() and path.stat().st_size == size:
        return path
    tmp = path.with_suffix(".part")
    subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","4","--retry-all-errors",
                    "--connect-timeout","15","--max-time","480","-o",str(tmp),row["download_url"]],check=True)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"Unexpected file size for {path.name}")
    if row["sha256"]:
        with tmp.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != row["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {path.name}")
    tmp.replace(path)
    print("ARCHIVE_VERIFIED",path.name,size,flush=True)
    return path

def main():
    side=int(sys.argv[1])
    with open("official_inventory.csv",encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    domains=sorted({r["domain_year"] for r in rows})
    target=domains[side-1::2]
    for domain in target:
        records=[r for r in rows if r["domain_year"]==domain]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch,records))
        print("DOMAIN_READY",domain,flush=True)

if __name__=="__main__":
    main()
