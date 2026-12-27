from pathlib import Path
import json
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
out={'progress':json.loads((t/'progress.json').read_text()) if (t/'progress.json').exists() else None,'golden':json.loads((t/'golden_equivalence.json').read_text()) if (t/'golden_equivalence.json').exists() else None,'log_tail':'\n'.join((t/'worker.log').read_text().splitlines()[-12:])}
print(json.dumps(out,ensure_ascii=False))
