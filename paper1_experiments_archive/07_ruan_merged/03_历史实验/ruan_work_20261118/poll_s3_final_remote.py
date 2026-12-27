from pathlib import Path
import json
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
out={'progress':json.loads((t/'progress.json').read_text()),'merge':json.loads((t/'merge_progress.json').read_text()) if (t/'merge_progress.json').exists() else None,'receipt':json.loads((t/'final_delivery_receipt.json').read_text()) if (t/'final_delivery_receipt.json').exists() else None,'merge_log_tail':'\n'.join((t/'merge.log').read_text().splitlines()[-10:])}
print(json.dumps(out,ensure_ascii=False))
