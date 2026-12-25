#!/usr/bin/env python3
"""Bind the final CAC contracts to P/W/ack.

Only finalization fields change: version/scope/sources/runtime/training lineage
were already fixed in the REVIEW drafts.  The evaluator, scenes, metrics and
data assets are untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "protocol_draft"
FINAL = ROOT / "final"
REMOTE = "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"
P_NAME = "pre3000_protocol_cac_20261120.json"
W_NAME = "P2_eval_wrapper_cac_20261120.json"
A_NAME = "joint_ack_SIGNED.json"
CM_NAME = "P2_eval_contract_cac_20261120_v1.json"
CD_NAME = "P2_derived_contract_cac_20261120_v1.json"
C_REVIEW = DRAFT / "P2_eval_contract_cac_20261120_v1_REVIEW.json"
D_REVIEW = DRAFT / "P2_derived_contract_cac_20261120_v1_REVIEW.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-at", default=datetime.now().astimezone().isoformat(timespec="seconds"))
    writer = parser.parse_args()

    p_hash = sha256(FINAL / P_NAME)
    w_hash = sha256(FINAL / W_NAME)
    a_hash = sha256(FINAL / A_NAME)
    ack = load(FINAL / A_NAME)
    if ack.get("signature_status") != "SIGNED_BY_BOTH_PARTIES" or ack.get("content_frozen") is not True:
        raise SystemExit("Ack is not a signed frozen acknowledgement")
    docs = {item["role"]: item["sha256"] for item in ack["documents"]}
    if docs != {"protocol": p_hash, "wrapper": w_hash}:
        raise SystemExit("Ack does not bind the current P/W bytes")

    for source, name in ((C_REVIEW, CM_NAME), (D_REVIEW, CD_NAME)):
        c = load(source)
        if c.get("version") != "ruan-fixed-eval-v2.2-cac-20261120":
            raise SystemExit("Unexpected contract version")
        if c.get("training_sources", {}).get("cac.py") is None:
            raise SystemExit("Contract does not name cac.py")
        c["execution_allowed"] = True
        c["contract_revision"] = "v1-cac-20261120-FINAL"
        c["training_delivery"] = {
            "path": f"{REMOTE}/{W_NAME}",
            "sha256": w_hash,
            "runtime_path": f"{REMOTE}/{P_NAME}",
            "runtime_sha256": p_hash,
            "confirmation_path": f"{REMOTE}/{A_NAME}",
            "confirmation_sha256": a_hash,
        }
        c["authorization"] = dict(c.get("authorization", {}))
        c["authorization"].update({
            "status": "FINALIZED_JOINTLY_SIGNED_PRECHECK_PENDING",
            "joint_confirmation_ref": {
                "path": f"{REMOTE}/{A_NAME}",
                "sha256": a_hash,
                "ruan_signed_at": ack["ruan_signed_at"],
                "gaohui_signed_at": ack["gaohui_signed_at"],
                "signature_status": ack["signature_status"],
                "ruan_signing_mode": ack.get("ruan_signing_mode"),
            },
            "signed": True,
            "signature_binding_note": "Contract binds the finalized wrapper and protocol byte hashes and the joint ack byte hash. P/W do not embed the ack hash to avoid a cyclic dependency.",
        })
        c["finalization"] = {
            "prepared_by": "高辉侧",
            "prepared_at": writer.prepared_at,
            "order_reference": "00_CAC方法扩展执行计划与交接清单_20261120.md §3",
            "protocol_sha256": p_hash,
            "wrapper_sha256": w_hash,
            "ack_sha256": a_hash,
            "rehearsal": False,
        }
        dump(FINAL / name, c)

    cm_hash, cd_hash = sha256(FINAL / CM_NAME), sha256(FINAL / CD_NAME)
    meta = {
        "generated_at": writer.prepared_at,
        "protocol": {"file": P_NAME, "sha256": p_hash},
        "wrapper": {"file": W_NAME, "sha256": w_hash},
        "ack": {"file": A_NAME, "sha256": a_hash},
        "main_contract": {"file": CM_NAME, "sha256": cm_hash},
        "derived_contract": {"file": CD_NAME, "sha256": cd_hash},
        "signed": True,
        "ready_for_deploy": True,
    }
    dump(FINAL / "contracts_meta.json", meta)
    (FINAL / "SHA256SUMS_CONTRACTS.txt").write_text(
        f"{p_hash}  {P_NAME}\n{w_hash}  {W_NAME}\n{a_hash}  {A_NAME}\n"
        f"{cm_hash}  {CM_NAME}\n{cd_hash}  {CD_NAME}\n",
        encoding="utf-8", newline="\n")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
