from pathlib import Path
from urllib.request import urlopen
import hashlib,zipfile,io,sys
import launch_flair_long100 as m

for n in (3,5):
    name=f"FLAIR_{n}methods_regions.zip"
    destination=Path(f"FLAIR-HUB_{n}组_云区分档配对与置信区间.zip")
    for attempt in range(4):
        try:
            cmd=f"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
line=$(grep '^ZIP_VERIFIED ' region100.log | grep -F '/{name}' | tail -1)
if [ -z "$line" ]; then echo PENDING; exit 0; fi
echo "$line"
aws s3 presign "${{line##* }}" --expires-in 600 --region us-west-2"""
            result=m.hosts.ssh(0,cmd).decode().splitlines()
            if result==["PENDING"]:
                print(name,"PENDING")
                break
            line,url=result
            tag,expected,key=line.split()
            assert key.endswith("/summary/"+name) and url.startswith("https://paper1-forty-20261125-7a4c.s3")
            if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest()==expected:
                print(destination,"OK")
                break
            with urlopen(url,timeout=120) as response:
                blob=response.read()
            assert hashlib.sha256(blob).hexdigest()==expected
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                assert z.testzip() is None
                assert len([p for p in z.namelist() if p.endswith("_receipt.txt")])==6*n
                for split in ["test","valid"]:
                    for metric in ["regions","retention","paired_bootstrap"]:
                        assert len(z.read(f"{split}_{metric}.csv"))>100
            destination.write_bytes(blob)
            destination.with_suffix(".sha256.txt").write_text(line+"\n")
            print("VERIFIED",destination,expected)
            break
        except Exception as e:
            print(type(e).__name__)
