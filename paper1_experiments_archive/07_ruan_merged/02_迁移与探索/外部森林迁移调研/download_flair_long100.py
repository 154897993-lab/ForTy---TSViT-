"""Download the two FLAIR archives after their verified S3 publication."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import io
import time
import zipfile
import launch_flair_long100 as launch

sha="953a038abb0c3314ecc2c1e6c08a0f169a589f32ed97eddc40ff06c64100c808"
base="s3://paper1-forty-20261125-7a4c/external-forest/flair-hub-main-v1/long100-v1/"+sha+"/summary/"
pending={
    "FLAIR_long100_3seeds.zip":("collect100.log","FLAIR-HUB_三种子温和训练前后与S3回执.zip","summary.csv"),
    "FLAIR_long100_external_test.zip":("collect-test100.log","FLAIR-HUB_长训练外部测试_云覆盖率与云区结果.zip","test_summary.csv"),
}
for attempt in range(480):
    for remote,(log,local,required) in list(pending.items()):
        try:
            command=f"""set -eu
cd /opt/dlami/nvme/flair-hub-main-v1
grep '^ZIP_VERIFIED ' {log} | tail -1
aws s3 presign {base+remote} --expires-in 600 --region us-west-2
"""
            receipt,url=launch.hosts.ssh(0,command).decode().splitlines()
            label,expected,s3=receipt.split()
            assert label=="ZIP_VERIFIED" and s3==base+remote and url.startswith("https://")
            with urlopen(url,timeout=90) as response:
                data=response.read()
            assert hashlib.sha256(data).hexdigest()==expected
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                assert archive.testzip() is None and required in archive.namelist()
            dest=Path(local)
            temp=dest.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(dest)
            dest.with_suffix(".sha256.txt").write_text(f"{expected}  {local}\n",encoding="utf-8")
            del pending[remote]
            print("DELIVERED",dest.resolve(),expected,flush=True)
        except Exception as exc:
            if attempt%10==0:
                print("WAITING",remote,type(exc).__name__,flush=True)
    if not pending:
        break
    time.sleep(30)
if pending:
    raise RuntimeError(f"Archives pending: {list(pending)}")
