#!/usr/bin/env python3
"""Finalize the main-B retry protocol (P) and wrapper (W) from the v2 REVIEW bytes.

This is step 1 of the order fixed by leader approval 43 section 3.1:
    finalize P/W -> compute P/W hashes -> both parties sign joint_ack
    -> compute ack hash -> finalize evaluation contracts -> deploy -> precheck

The script does NOT sign anything.  It writes final P/W candidates whose exact
byte hashes are then bound by joint_ack_SIGNED.json.  Do not deploy these files
until the signed ack exists and the final contracts have been generated.

Run from the repository workspace, with the codex conda environment:
    conda run -n codex python finalize_pw.py --prepared-at 2026-11-19T23:54:37+08:00
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

# Fixed final names, proposed by the Gao Hui side and to be confirmed by Ruan
# before signing.  If Ruan insists on different names, everything downstream
# must be regenerated from this step.
FINAL_PROTOCOL = "pre3000_protocol_mainB_retry_30pct.json"
FINAL_WRAPPER = "P2_eval_wrapper_mainB_retry.json"
FINAL_ACK = "joint_ack_SIGNED.json"
FINAL_MAIN_CONTRACT = "P2_eval_contract_mainB_retry_v3.json"
FINAL_DERIVED_CONTRACT = "P2_derived_contract_mainB_retry_v3.json"

DEFAULT_REMOTE_ROOT = "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1"
DEFAULT_SRC = Path(r"D:\zzzzz\Chong\第二周\阮\第三批交付\给高辉_主B重试43号确认包_20261119_v2\合同")
DEFAULT_EVIDENCE = Path(r"D:\zzzzz\Chong\第二周\阮\第三批交付\给高辉_主B重试43号确认包_20261119_v2")
DEFAULT_OUT = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")

P_REVIEW = "pre3000_protocol_mainB_retry_30pct_REVIEW.json"
W_REVIEW = "P2_eval_wrapper_mainB_retry_REVIEW.json"
LEADER_43 = "43_主B开发重试组长批复_20261119.md"
DIAG_39 = "39_主B干净场景退化诊断与重试建议_20261119.md"
TABLE_06 = "06_30pct参数方案与训练协议说明.md"
SENS_03 = "03_旧结果与30pct敏感性估算.csv"
RECALC_00 = "00_诊断复算_非39号原件.md"

CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def remote(root: str, name: str) -> str:
    return root.rstrip("/") + "/" + name


def check_source_evidence(protocol: dict, evidence: Path) -> dict:
    """Fail loudly if the reviewed evidence bytes have drifted."""
    paths = {
        "leader_43": evidence / "合同" / LEADER_43,
        "diagnosis_39": evidence / DIAG_39,
        "parameter_table_06": evidence / TABLE_06,
        "sensitivity_03": evidence / SENS_03,
        "independent_recalc_00": evidence / RECALC_00,
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing evidence files: {missing}")
    hashes = {name: sha256(path) for name, path in paths.items()}
    ce = protocol["change_evidence"]
    expected = {
        "leader_43": ce["leader_43_sha256"],
        "diagnosis_39": ce["required_39_original_sha256"],
        "parameter_table_06": ce["parameter_table_sha256"],
        "sensitivity_03": ce["sensitivity_table_sha256"],
        "independent_recalc_00": ce["independent_recalculation_sha256"],
    }
    mismatch = {
        name: {"expected": expected[name], "actual": hashes[name]}
        for name in hashes
        if expected[name] != hashes[name]
    }
    if mismatch:
        raise SystemExit(f"Evidence hash mismatch: {json.dumps(mismatch, ensure_ascii=False)}")
    return {"paths": {k: str(v) for k, v in paths.items()}, "hashes": hashes}


def validate_sources(protocol: dict, wrapper: dict) -> None:
    if protocol.get("version") != "P2_PRE3000_MAINB_RETRY_20261119_V1":
        raise SystemExit("Unexpected protocol version")
    if protocol.get("frozen") is not False or protocol.get("execution_allowed") is not False:
        raise SystemExit("Source protocol must still be the REVIEW draft")
    if protocol.get("official_test_allowed") is not False or protocol.get("test_allowed") is not False:
        raise SystemExit("Source protocol must keep official test sealed")
    if protocol.get("official_test") != "SEALED":
        raise SystemExit("Source protocol official_test must be SEALED")
    if protocol["clouds"]["settings"]["probability"] != 0.3:
        raise SystemExit("Reviewed parameter is not 0.30")
    if protocol["clouds"]["provider"] != "ruan_cloud_provider_v1_2:augment":
        raise SystemExit("Unexpected cloud provider")
    if protocol["delivery"]["scope"] != "P2_PRE3000_MAINB_RETRY_20261119_V1":
        raise SystemExit("Unexpected delivery scope")

    if wrapper.get("version") != "P2_PROVISIONAL_EVAL_WRAPPER_20261118":
        raise SystemExit("Final wrapper must keep the hard-coded compatible version")
    if wrapper.get("frozen") is not False or wrapper.get("P2_allowed") is not False:
        raise SystemExit("Source wrapper must still be the REVIEW draft")
    if wrapper.get("scope") != protocol["delivery"]["scope"]:
        raise SystemExit("Wrapper scope differs from protocol delivery scope")
    if wrapper.get("official_test_allowed") is not False:
        raise SystemExit("Wrapper must keep official test sealed")
    if Path(protocol["delivery"]["protocol"]).name != W_REVIEW:
        raise SystemExit("Protocol delivery.protocol does not point to the v2 REVIEW wrapper")

    # The final contract's read_contract requires wrapper.evaluator_sources ==
    # contract.parent_evaluator_sources.  Keep the reviewed mapping untouched.
    required = {
        "common.py",
        "contracts_v2.py",
        "evaluate_v2.py",
        "metrics_v2.py",
        "paired_v2.py",
        "scenes_v2.py",
        "vendor/__init__.py",
        "vendor/cloud_haze.py",
        "vendor/forest_unet.py",
    }
    if set(wrapper.get("evaluator_sources", {})) != required:
        raise SystemExit("Wrapper evaluator_sources is not the reviewed nine-file set")

    # The training sandbox and contract check this exact block equality.
    if protocol["training"] != {
        "epochs": 100,
        "batch_size": 32,
        "eval_batch_size": 32,
        "workers": 0,
        "cpu_threads": 4,
        "base_channels": 16,
        "lr": 0.001,
        "weight_decay": 0.0,
        "betas": [0.9, 0.9999],
        "eps": 1e-8,
        "grad_clip_norm": 10.0,
        "precision": "float32",
        "deterministic": True,
        "measure_train": False,
        "select_metric": "macro_f1",
    }:
        raise SystemExit("Training block differs from the frozen settings")
    if protocol["training_seeds"] != [20261113, 20261114, 20261115]:
        raise SystemExit("Training seeds differ from 43 approval")
    if protocol["retry_plan"]["allowed_group_seed_pairs"] != [
        ["B_ind", 20261113],
        ["B_ind", 20261114],
        ["B_ind", 20261115],
    ]:
        raise SystemExit("Allowed group/seed pairs differ from 43 approval")


def finalization_notes() -> list[str]:
    return [
        "39号§六.3的“三种子同向”按43号§二.2解释为仅适用于S1/S2/S3；S0只判三种子均值≥−1，不要求同向。",
        "43号§三.2引用的06号哈希ee8bb3a5…对应修订前v1；43号§三.6要求修正06号措辞后，v2 06号为244a847b…；参数值与方案未变，参数表内容以v2 06号为准。",
        "43号§三.6的措辞“300,000个样本-轮次（3,000×100）”已落入06号。",
        "P/W不内嵌joint_ack哈希，以避免“ack绑定P/W、P/W又绑定ack”的循环哈希；joint_ack以P/W的精确字节哈希绑定二者，两份最终评估合同再绑定ack哈希。",
        "P/W中的authorization.signed保持false是时间顺序事实：定稿时尚未签署；签署由joint_ack_SIGNED.json记录，合同签署状态为true。",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--evidence-src", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument(
        "--prepared-at",
        default="2026-11-19T23:54:37+08:00",
        help="Real generation timestamp recorded in finalization blocks.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src = args.src
    p_review = src / P_REVIEW
    w_review = src / W_REVIEW
    for path in (p_review, w_review):
        if not path.is_file():
            raise SystemExit(f"Missing source file: {path}")

    protocol = load_json(p_review)
    wrapper = load_json(w_review)
    validate_sources(protocol, wrapper)
    evidence = check_source_evidence(protocol, args.evidence_src)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    p_out = out / FINAL_PROTOCOL
    w_out = out / FINAL_WRAPPER
    if not args.force and (p_out.exists() or w_out.exists()):
        raise SystemExit("Final P/W already exist; use --force only after an explicit decision")

    common_finalization = {
        "prepared_by": "高辉侧",
        "prepared_at": args.prepared_at,
        "order_reference": "43_主B开发重试组长批复_20261119.md §三.1",
        "source_review_protocol": P_REVIEW,
        "source_review_protocol_sha256": sha256(p_review),
        "source_review_wrapper": W_REVIEW,
        "source_review_wrapper_sha256": sha256(w_review),
        "not_a_signature": True,
        "next_step": "Fill joint_ack_TO_SIGN.json with both parties' real consent texts and timestamps; sign_ack.py writes joint_ack_SIGNED.json; then finalize_contracts.py.",
        "do_not_deploy_until_signed": True,
    }
    bridge = {
        "joint_confirmation_ref": None,
        "joint_confirmation_path": remote(args.remote_root, FINAL_ACK),
        "joint_confirmation_sha256": None,
        "signed": False,
        "signature_status": "FINALIZED_AWAITING_JOINT_ACK",
        "signature_binding_note": "The ack binds the exact SHA256 of this file. The ack hash is intentionally not embedded here to avoid a cyclic hash dependency; deployment requires joint_ack_SIGNED.json in the same directory.",
    }

    p = json.loads(json.dumps(protocol))
    p["frozen"] = True
    p["execution_allowed"] = True
    p["freeze_status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK"
    p["batch_status"] = "batch 32 carried over; retry finalized for joint signature and precheck"
    p["delivery"]["protocol"] = remote(args.remote_root, FINAL_WRAPPER)
    p["authorization"].update(bridge)
    p["authorization"]["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK"
    p["finalization"] = dict(common_finalization)
    p["finalization_notes"] = finalization_notes()

    w = json.loads(json.dumps(wrapper))
    w["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK"
    w["frozen"] = True
    w["P2_allowed"] = True
    w["execution_allowed"] = True
    w["authorization"].update(bridge)
    w["authorization"]["status"] = "FINALIZED_AWAITING_JOINT_ACK_AND_G1_G8_PRECHECK"
    w["note"] = "主B重试训练血缘包装器最终版；43号批准方案/规则/预算，签署与预检完成后方可训练。"
    w["finalization"] = dict(common_finalization)
    w["finalization_notes"] = finalization_notes()

    write_json(p_out, p)
    write_json(w_out, w)

    p_hash, w_hash = sha256(p_out), sha256(w_out)
    meta = {
        "generated_at": args.prepared_at,
        "generated_by": "高辉侧 finalize_pw.py",
        "remote_root": args.remote_root.rstrip("/"),
        "source": {
            "protocol_review": {"file": P_REVIEW, "sha256": common_finalization["source_review_protocol_sha256"]},
            "wrapper_review": {"file": W_REVIEW, "sha256": common_finalization["source_review_wrapper_sha256"]},
            "evidence": evidence,
        },
        "final": {
            "protocol": {"file": FINAL_PROTOCOL, "path": remote(args.remote_root, FINAL_PROTOCOL), "sha256": p_hash},
            "wrapper": {"file": FINAL_WRAPPER, "path": remote(args.remote_root, FINAL_WRAPPER), "sha256": w_hash},
            "ack": {"file": FINAL_ACK, "path": remote(args.remote_root, FINAL_ACK), "sha256": None},
            "main_contract": {"file": FINAL_MAIN_CONTRACT, "path": remote(args.remote_root, FINAL_MAIN_CONTRACT), "sha256": None},
            "derived_contract": {"file": FINAL_DERIVED_CONTRACT, "path": remote(args.remote_root, FINAL_DERIVED_CONTRACT), "sha256": None},
        },
        "checks": {
            "protocol_frozen": p["frozen"],
            "protocol_execution_allowed": p["execution_allowed"],
            "wrapper_frozen": w["frozen"],
            "wrapper_P2_allowed": w["P2_allowed"],
            "wrapper_version_compatible": w["version"],
            "probability": p["clouds"]["settings"]["probability"],
            "training_seeds": p["training_seeds"],
            "allowed_group_seed_pairs": p["retry_plan"]["allowed_group_seed_pairs"],
            "official_test_sealed": p["official_test"] == "SEALED" and not p["official_test_allowed"] and not p["test_allowed"],
            "evidence_hashes_match": True,
        },
        "ready_for_joint_ack": True,
        "signature_fields_pending": [
            "ruan_consent",
            "gaohui_consent",
            "ruan_signed_at",
            "gaohui_signed_at",
            "leader_written_approval.time (optional)",
        ],
        "do_not_deploy_until_signed": True,
        "next_step": "make_ack_template.py",
    }
    write_json(out / "finalization_meta.json", meta)
    (out / "SHA256SUMS_PW.txt").write_text(
        f"{p_hash}  {FINAL_PROTOCOL}\n{w_hash}  {FINAL_WRAPPER}\n", encoding="utf-8", newline="\n"
    )

    print(json.dumps({
        "protocol": {"file": str(p_out), "sha256": p_hash},
        "wrapper": {"file": str(w_out), "sha256": w_hash},
        "ready_for_joint_ack": True,
        "do_not_deploy_until_signed": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
