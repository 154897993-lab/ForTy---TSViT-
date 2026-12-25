#!/usr/bin/env python3
"""Record the sign-pre confirmation table and evidence hashes.

Hashes live here, not inside the protocol, so the protocol bytes never depend on
the evidence files that its own runs produce.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence" / "server_probe_20261120"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add(name: str) -> dict:
    path = EVID / name
    return {"file": f"evidence/server_probe_20261120/{name}", "sha256": sha256(path) if path.is_file() else None,
            "exists": path.is_file()}


magnitude = json.loads((EVID / "magnitude_20261120.json").read_text(encoding="utf-8"))
g9_unit = json.loads((EVID / "g9_unit_check_20261120.json").read_text(encoding="utf-8"))
g9_path = json.loads((EVID / "g9_true_path.json").read_text(encoding="utf-8"))
g10 = json.loads((EVID / "g10_contract_probe.json").read_text(encoding="utf-8"))

record = {
    "date": "2026-11-20",
    "scope": "P2_PRE3000_CAC_20261120_V1",
    "prepared_by": "高辉侧",
    "confirmation_table": {
        "alpha": 1.0,
        "lambda": 1.0,
        "temperature": 1.0,
        "values_status": "LOCKED",
        "segmentation_mask": "target != IGNORE_INDEX for both Lseg terms",
        "kl_mask": "same valid-label mask; per-pixel per-class sum, mean over valid pixels",
        "optical_validity_extra_mask": False,
        "cloud_region_weighting": False,
        "all_ignore_batch": "audit only; no backward/optimizer/BatchNorm update",
        "forward_order": ["clean", "cloud"],
        "cloud_probability_training": 1.0,
        "validation_scene": "clean single view",
        "training_protocol_draft": "protocol_draft/pre3000_protocol_cac_20261120_REVIEW.json",
        "g9_g10_delivery": "已在本轮签前完成；部署后生产预检复跑",
    },
    "magnitude": {
        "environment": magnitude["environment"],
        "seed": magnitude["seed"],
        "batch_size": magnitude["batch_size"],
        "batch_ids": magnitude["ids"],
        "valid_pixels": magnitude["valid_pixels"],
        "loss_clean": magnitude["loss_clean"],
        "loss_cloud": magnitude["loss_cloud"],
        "loss_kl": magnitude["loss_kl"],
        "weighted_cloud_over_clean": magnitude["weighted_cloud_pp_over_clean"],
        "weighted_kl_over_clean": magnitude["weighted_kl_over_clean"],
        "grad_norm_clean": magnitude["grad_norm_clean"],
        "grad_norm_cloud": magnitude["grad_norm_cloud"],
        "grad_norm_kl": magnitude["grad_norm_kl"],
        "grad_ratio_weighted_cloud_over_clean": magnitude["grad_ratio_weighted_cloud_over_clean"],
        "grad_ratio_weighted_kl_over_clean": magnitude["grad_ratio_weighted_kl_over_clean"],
        "initial_trunk_sha256": magnitude["initial_trunk_sha256"],
        "cloud_applied": magnitude["cloud_applied"],
        "conclusion": "no component dominates; keep alpha=lambda=1.0 and T=1",
    },
    "g9": {
        "unit_status": g9_unit["status"],
        "unit_checks": {c["id"]: c["status"] for c in g9_unit["checks"]},
        "true_path_status": g9_path["status"],
        "training_forward_count": g9_path["training_forward_count"],
        "pairs_ok": g9_path["pairs_ok"],
        "order_clean_then_cloud_ok": g9_path["order_clean_then_cloud_ok"],
        "validation_clean_only": g9_path["validation_clean_only"],
        "first_step_losses": g9_path["first_step"],
    },
    "g10": {
        "contract_status": g10["status"],
        "checks": {c["id"]: c["status"] for c in g10["checks"]},
        "first_pair_audit": g9_path["first_pair_audit"],
    },
    "evidence": {
        "magnitude": add("magnitude_20261120.json"),
        "g9_unit": add("g9_unit_check_20261120.json"),
        "g9_true_path": add("g9_true_path.json"),
        "g10_contract": add("g10_contract_probe.json"),
        "probe_protocol": add("pre3000_protocol_cac_20261120_PROBE.json"),
    },
}
out = ROOT / "sign_pre_manifest_20261120.json"
out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"out": str(out), "magnitude": record["magnitude"]["conclusion"],
                  "g9": record["g9"]["true_path_status"], "g10": record["g10"]["contract_status"]},
                 ensure_ascii=False, indent=2))
