from pathlib import Path
import json
t=Path('/root/autodl-tmp/paper1_forty_unet/contracts/P2_formal_eval_20261118_v2')
out={'derived':json.loads((t/'derived_job_status.json').read_text()),'delivery':json.loads((t/'delivery_receipt.json').read_text()) if (t/'delivery_receipt.json').exists() else None,'finalize_log_tail':'\n'.join((t/'finalize_job.log').read_text().splitlines()[-10:])}
print(json.dumps(out,ensure_ascii=False))
