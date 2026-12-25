import copy
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "final" / "pre3000_protocol_cac_20261120.json"
if not source.is_file():
    source = root / "protocol_draft" / "pre3000_protocol_cac_20261120_REVIEW.json"
p = json.loads(source.read_text(encoding="utf-8"))
q = copy.deepcopy(p)
q["frozen"] = True
q["freeze_status"] = "PROBE_ONLY_NOT_FORMAL_NOT_SIGNED"
q["execution_allowed"] = False
q["data"]["limits"] = {"train": 32, "validation": 32}
q["training"] = dict(q["training"])
q["training"]["epochs"] = 1
q["training"]["select_metric"] = "miou"
q["training"]["measure_train"] = False
q["cac"] = dict(q["cac"])
q["cac"]["value_status"] = "PROBE_ONLY"
q.pop("delivery", None)
(root / "probe" / "pre3000_protocol_cac_20261120_PROBE.json").write_text(
    json.dumps(q, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("probe regenerated")
