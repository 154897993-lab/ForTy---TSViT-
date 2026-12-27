from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, io, json, zipfile

base = Path("delivery")
base.mkdir(exist_ok=True)
archive = base / "overnight_verified.zip"
temporary = archive.with_suffix(".part")
entries = [
    ("01_第一轮", Path("six/six.zip"), Path("six/main.log")),
    ("02_第二轮", Path("night/FLAIR_frozen_night.zip"), Path("night/main.log")),
    ("03_七项补测", Path("seven/flair-seven-v1.zip"), Path("seven/main.log")),
]
for phase in sorted(Path("opt").iterdir()):
    log = phase / "log"
    result = phase / f"flair-opt-v1-{phase.name}.zip"
    if log.is_file() and "S3_VERIFIED " in log.read_text(errors="replace"):
        entries.append((f"04_后续优化/{phase.name}", result, log))
index = io.StringIO(newline="")
rows = csv.writer(index)
rows.writerow(["组别","文件","SHA256","S3地址","核验记录"])
with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as z:
    for group, result, log in entries:
        receipt = result.parent / "receipt.txt"
        expected, uri = receipt.read_text().split()
        assert uri.endswith("/" + result.name)
        with result.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, result
        upload_lines = [line for line in log.read_text(errors="replace").splitlines() if "S3_VERIFIED" in line]
        assert upload_lines
        receipt_hash = hashlib.sha256(receipt.read_bytes()).hexdigest()
        assert receipt_hash in upload_lines[-1], receipt
        z.write(result, f"{group}/{result.name}")
        z.write(receipt, f"{group}/S3回执.txt")
        rows.writerow([group,result.name,expected,uri,upload_lines[-1]])
        with zipfile.ZipFile(result) as original:
            assert original.testzip() is None, result
            for name in original.namelist():
                if name.endswith(".csv") and ("/report/" in name or name in {"six/summary.csv","six/delta.csv"}):
                    z.writestr(f"结果速查/{group}/{Path(name).name}", original.read(name), compress_type=zipfile.ZIP_DEFLATED)
    z.writestr("S3核验索引.csv",index.getvalue().encode("utf-8-sig"))
    z.writestr("交付说明.txt", f"归档时间 UTC {datetime.now(timezone.utc).isoformat()}\n已核验 {len(entries)} 套 ZIP，含 {len(entries)-3} 批后续优化。\n每套 ZIP 保留原始的 S3 回执。结果速查提供汇总 CSV，地块明细在原包内。\n后续优化的重复时相抽样用于敏感性分析，属于同一批地块上的重复试验。\n")
with zipfile.ZipFile(temporary) as z:
    assert z.testzip() is None
temporary.replace(archive)
with archive.open("rb") as stream:
    print("DELIVERY", len(entries), archive.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest())
