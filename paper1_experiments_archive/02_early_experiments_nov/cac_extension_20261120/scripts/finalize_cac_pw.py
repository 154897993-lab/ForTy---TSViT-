#!/usr/bin/env python3
"""Finalize CAC P/W from the locked REVIEW drafts.

The REVIEW drafts stay frozen=false; this script flips only the finalization
flags and the delivery pointer, records source hashes and a real timestamp, and
writes the exact bytes that the joint ack will bind.  It never signs anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "protocol_draft"
OUT = ROOT / "final"

P_REVIEW = DRAFT / "pre3000_protocol_cac_20261120_REVIEW.json"
W_REVIEW = DRAFT / "P2_eval_wrapper_cac_20261120_REVIEW.json"
P_NAME = "pre3000_protocol_cac_20261120.json"
W_NAME = "P2_eval_wrapper_cac_20261120.json"
A_NAME = "joint_ack_SIGNED.json"
REMOTE = "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"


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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p, w = load(P_REVIEW), load(W_REVIEW)
    if p.get("frozen") is not False or p.get("execution_allowed") is not False:
        raise SystemExit("Source protocol is not the REVIEW draft")
    if p.get("cac", {}).get("value_status") != "LOCKED_BY_SIGN_PRE_MAGNITUDE_CHECK":
        raise SystemExit("CAC values are not locked by the sign-pre magnitude check")
    if float(p["clouds"]["settings"]["probability"]) != 1.0:
        raise SystemExit("CAC cloud probability is not 1.0")
    if w.get("version") != "P2_PROVISIONAL_EVAL_WRAPPER_20261118":
        raise SystemExit("Wrapper version must stay read_contract compatible")

    OUT.mkdir(parents=True, exist_ok=True)
    p_path, w_path = OUT / P_NAME, OUT / W_NAME
    if not args.force and (p_path.exists() or w_path.exists()):
        raise SystemExit("Final P/W already exist; use --force only after an explicit decision")

    common = {
        "prepared_by": "高辉侧",
        "prepared_at": args.prepared_at,
        "order_reference": "00_CAC方法扩展执行计划与交接清单_20261120.md §2–§3",
        "source_review_protocol": P_REVIEW.name,
        "source_review_protocol_sha256": sha256(P_REVIEW),
        "source_review_wrapper": W_REVIEW.name,
        "source_review_wrapper_sha256": sha256(W_REVIEW),
        "not_a_signature": True,
        "next_step": "joint_ack binds these exact bytes; then finalize contracts and deploy",
        "do_not_deploy_until_signed": True,
    }
    bridge = {
        "joint_confirmation_ref": None,
        "joint_confirmation_path": f"{REMOTE}/{A_NAME}",
        "joint_confirmation_sha256": None,
        "signed": False,
        "signature_status": "FINALIZED_AWAITING_JOINT_ACK",
        "signature_binding_note": "The ack binds the exact SHA256 of this file; the ack hash is not embedded here to avoid a cyclic dependency.",
    }

    pf = json.loads(json.dumps(p))
    pf["frozen"] = True
    pf["execution_allowed"] = True
    pf["freeze_status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G10_PRECHECK"
    pf["delivery"]["protocol"] = f"{REMOTE}/{W_NAME}"
    pf["authorization"].update(bridge)
    pf["authorization"]["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G10_PRECHECK"
    pf["finalization"] = dict(common)
    dump(p_path, pf)

    wf = json.loads(json.dumps(w))
    wf["frozen"] = True
    wf["execution_allowed"] = True
    wf["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G10_PRECHECK"
    wf["authorization"].update(bridge)
    wf["authorization"]["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G10_PRECHECK"
    wf["finalization"] = dict(common)
    dump(w_path, wf)

    p_hash, w_hash = sha256(p_path), sha256(w_path)
    meta = {
        "generated_at": args.prepared_at,
        "final": {
            "protocol": {"file": P_NAME, "path": f"{REMOTE}/{P_NAME}", "sha256": p_hash},
            "wrapper": {"file": W_NAME, "path": f"{REMOTE}/{W_NAME}", "sha256": w_hash},
            "ack": {"file": A_NAME, "path": f"{REMOTE}/{A_NAME}", "sha256": None},
        },
        "review": {"protocol_sha256": common["source_review_protocol_sha256"],
                   "wrapper_sha256": common["source_review_wrapper_sha256"]},
        "checks": {
            "alpha": pf["cac"]["alpha"], "lambda": pf["cac"]["lambda"],
            "temperature": pf["cac"]["temperature"],
            "cloud_probability": pf["clouds"]["settings"]["probability"],
            "training_seeds": pf["training_seeds"],
            "official_test_sealed": pf["official_test"] == "SEALED",
            "value_status": pf["cac"]["value_status"],
        },
        "ready_for_joint_ack": True,
        "do_not_deploy_until_signed": True,
    }
    (OUT / "finalization_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "SHA256SUMS_PW.txt").write_text(f"{p_hash}  {P_NAME}\n{w_hash}  {W_NAME}\n", encoding="utf-8", newline="\n")
    print(json.dumps({"protocol": {"file": str(p_path), "sha256": p_hash},
                      "wrapper": {"file": str(w_path), "sha256": w_hash}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
