#!/usr/bin/env python3
"""Finalize the main and derived evaluation contracts after the joint ack.

Order per leader approval 43 section 3.1:
    finalized P/W -> joint_ack_SIGNED.json -> final contracts -> deploy -> precheck

This script refuses unsigned/DRYRUN acks and refuses byte drift.  It rewrites
only the finalization fields and the lineage paths/hashes; evaluator sources,
training sources, data/scene/G hashes, rules and completion rule stay exactly
as reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

FINAL_PROTOCOL = "pre3000_protocol_mainB_retry_30pct.json"
FINAL_WRAPPER = "P2_eval_wrapper_mainB_retry.json"
FINAL_ACK = "joint_ack_SIGNED.json"
FINAL_MAIN = "P2_eval_contract_mainB_retry_v3.json"
FINAL_DERIVED = "P2_derived_contract_mainB_retry_v3.json"
MAIN_REVIEW = "P2_eval_contract_mainB_retry_v3_REVIEW.json"
DERIVED_REVIEW = "P2_derived_contract_mainB_retry_v3_REVIEW.json"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"

DEFAULT_SRC = Path(r"D:\zzzzz\Chong\第二周\阮\第三批交付\给高辉_主B重试43号确认包_20261119_v2\合同")
DEFAULT_CANDIDATE = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")
DEFAULT_REMOTE_ROOT = "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1"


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


def contract_finalization_notes() -> list[str]:
    return [
        "P2_allowed=true仅为read_contract代码兼容标志，不表示首轮P2矩阵完整、首轮正式有效或授权开跑。",
        "39号§六.3的“三种子同向”按43号§二.2解释为仅适用于S1/S2/S3；S0只判三种子均值≥−1，不要求同向。",
        "43号§三.2引用的06号哈希ee8bb3a5…对应修订前v1；43号§三.6要求修正06号措辞后，v2 06号为244a847b…；参数值与方案未变。",
        "合同绑定finalized P/W的精确字节哈希与joint_ack的精确字节哈希；P/W不内嵌ack哈希，以避免循环哈希。",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--contract-revision", default="v3-mainB-retry-43-FINAL-20261119")
    parser.add_argument("--prepared-at", default=datetime.now().astimezone().isoformat(timespec="seconds"))
    parser.add_argument("--rehearsal", action="store_true", help="Internal dry-run only; uses a DRYRUN ack and requires a rehearsal path.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p_path = args.candidate / FINAL_PROTOCOL
    w_path = args.candidate / FINAL_WRAPPER
    a_path = args.candidate / FINAL_ACK
    for path in (p_path, w_path, a_path):
        if not path.is_file():
            raise SystemExit(f"Missing final file: {path}")

    p, w, ack = load_json(p_path), load_json(w_path), load_json(a_path)
    if p.get("frozen") is not True or p.get("execution_allowed") is not True:
        raise SystemExit("Protocol is not finalized")
    if p.get("official_test_allowed") is not False or p.get("test_allowed") is not False:
        raise SystemExit("Protocol official test is not sealed")
    if w.get("frozen") is not True or w.get("P2_allowed") is not True:
        raise SystemExit("Wrapper is not finalized")
    if w.get("version") != "P2_PROVISIONAL_EVAL_WRAPPER_20261118":
        raise SystemExit("Wrapper version is not the compatible frozen value")
    if Path(p["delivery"]["protocol"]).name != FINAL_WRAPPER:
        raise SystemExit("Protocol does not point to the final wrapper")
    if p["delivery"]["scope"] != w["scope"]:
        raise SystemExit("Scope mismatch")

    if args.rehearsal:
        if "rehearsal" not in args.remote_root.lower() or "rehearsal" not in str(args.out).lower():
            raise SystemExit("Rehearsal mode requires a rehearsal remote-root and rehearsal output path")
        if not ack.get("DRYRUN_NOT_A_SIGNATURE"):
            raise SystemExit("Rehearsal mode requires the clearly marked DRYRUN ack")
    else:
        if ack.get("DRYRUN_NOT_A_SIGNATURE"):
            raise SystemExit("DRYRUN ack is not a signature")
        if ack.get("signature_status") != "SIGNED_BY_BOTH_PARTIES":
            raise SystemExit("Ack is not signed by both parties")
    if ack.get("content_frozen") is not True:
        raise SystemExit("Ack content_frozen is not true")
    if ack.get("ruan_consent") != CONSENT or ack.get("gaohui_consent") != CONSENT:
        raise SystemExit("Ack consent strings are not exact")
    if not ack.get("ruan_signed_at") or not ack.get("gaohui_signed_at"):
        raise SystemExit("Ack signature times are missing")

    p_hash, w_hash, a_hash = sha256(p_path), sha256(w_path), sha256(a_path)
    docs = {doc.get("role"): doc for doc in ack.get("documents", [])}
    if set(docs) != {"protocol", "wrapper"}:
        raise SystemExit("Ack documents are incomplete")
    if docs["protocol"]["sha256"] != p_hash or docs["wrapper"]["sha256"] != w_hash:
        raise SystemExit("Ack does not bind the current P/W bytes")
    if docs["protocol"]["path"] != remote(args.remote_root, FINAL_PROTOCOL):
        raise SystemExit("Ack protocol path mismatch")
    if docs["wrapper"]["path"] != remote(args.remote_root, FINAL_WRAPPER):
        raise SystemExit("Ack wrapper path mismatch")

    prepared = datetime.fromisoformat(args.prepared_at)
    if prepared.tzinfo is None:
        raise SystemExit("--prepared-at must include a timezone")
    ruan_at = datetime.fromisoformat(ack["ruan_signed_at"])
    gaohui_at = datetime.fromisoformat(ack["gaohui_signed_at"])
    if ruan_at > prepared or gaohui_at > prepared:
        raise SystemExit("Contract finalization time precedes a signature")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    main_out, derived_out = out / FINAL_MAIN, out / FINAL_DERIVED
    if not args.force and (main_out.exists() or derived_out.exists()):
        raise SystemExit("Final contracts already exist; use --force only after an explicit decision")

    results = {}
    for review_name, final_path, label in (
        (MAIN_REVIEW, main_out, "main"),
        (DERIVED_REVIEW, derived_out, "derived"),
    ):
        src_path = args.src / review_name
        if not src_path.is_file():
            raise SystemExit(f"Missing contract draft: {src_path}")
        c = load_json(src_path)
        if c.get("version") != "ruan-fixed-eval-v2.2-p2-lineage-20261118":
            raise SystemExit(f"{review_name}: unexpected version")
        if c.get("frozen") is not False or c.get("P2_allowed") is not False:
            raise SystemExit(f"{review_name}: source is not a REVIEW draft")
        if c.get("official_test_allowed") is not False or c.get("split") != "validation":
            raise SystemExit(f"{review_name}: test/validation boundary drifted")
        if c.get("stage") != "p2_pre3000_atomic10_review_v1_20261118":
            raise SystemExit(f"{review_name}: stage drifted")
        if c.get("training_delivery", {}).get("confirmation_sha256") is not None:
            raise SystemExit(f"{review_name}: draft already has a confirmation hash")
        if len(c.get("training_sources", {})) != 18:
            raise SystemExit(f"{review_name}: training_sources is not the reviewed 18-file set")
        if set(c.get("runtime_configs", {})) != {"A", "D", "B_ind", "B_ind_D", "B_ovl", "B_ovl_D", "G", "B_mul"}:
            raise SystemExit(f"{review_name}: runtime_configs group set drifted")
        if c.get("confirmed_training_settings") != p["training"]:
            raise SystemExit(f"{review_name}: training settings differ from protocol")
        if c.get("allowed_group_seed_pairs") != p["retry_plan"]["allowed_group_seed_pairs"]:
            raise SystemExit(f"{review_name}: allowed pairs differ from protocol")
        if c.get("training_seeds") != p["training_seeds"]:
            raise SystemExit(f"{review_name}: training seeds differ from protocol")
        completion_rule = c.get("completion_rule", "")
        if "S0 只判均值" not in completion_rule and "S0只判均值" not in completion_rule:
            raise SystemExit(f"{review_name}: completion_rule lost the 43 S0 rule")
        if c.get("rules", {}).get("retry_gate_43") != p["retry_plan"]["retry_gate_43"]:
            raise SystemExit(f"{review_name}: retry gate differs from protocol")
        if c.get("data", {}).get("manifest_sha256") != p["data"]["manifest_sha256"]:
            raise SystemExit(f"{review_name}: data manifest differs from protocol")
        if c.get("scenes", {}).get("manifest_sha256") != p["evaluation"]["manifest_sha256"]:
            raise SystemExit(f"{review_name}: eval manifest differs from protocol")
        if c.get("g_fill_stats", {}).get("sha256") != p["g"]["fill_stats_sha256"]:
            raise SystemExit(f"{review_name}: G stats differ from protocol")

        f = json.loads(json.dumps(c))
        f["frozen"] = True
        f["P2_allowed"] = True
        f["execution_allowed"] = True
        f["contract_revision"] = args.contract_revision + ("-REHEARSAL" if args.rehearsal else "")
        f["training_delivery"]["path"] = remote(args.remote_root, FINAL_WRAPPER)
        f["training_delivery"]["sha256"] = w_hash
        f["training_delivery"]["runtime_path"] = remote(args.remote_root, FINAL_PROTOCOL)
        f["training_delivery"]["runtime_sha256"] = p_hash
        f["training_delivery"]["confirmation_path"] = remote(args.remote_root, FINAL_ACK)
        f["training_delivery"]["confirmation_sha256"] = a_hash
        f["runtime_configs"] = {group: remote(args.remote_root, FINAL_PROTOCOL) for group in f["runtime_configs"]}
        if args.rehearsal:
            f["authorization"]["status"] = "REHEARSAL_NOT_A_SIGNATURE"
            f["authorization"]["signed"] = False
            f["REHEARSAL_NOT_A_SIGNATURE"] = True
            f["authorization"]["joint_confirmation_ref"] = {
                "path": remote(args.remote_root, FINAL_ACK),
                "sha256": a_hash,
                "ruan_signed_at": ack["ruan_signed_at"],
                "gaohui_signed_at": ack["gaohui_signed_at"],
                "signature_status": "DRYRUN_NOT_A_SIGNATURE",
            }
        else:
            f["authorization"]["status"] = "FINALIZED_JOINTLY_SIGNED_PRECHECK_PENDING"
            f["authorization"]["signed"] = True
            f["authorization"]["joint_confirmation_ref"] = {
                "path": remote(args.remote_root, FINAL_ACK),
                "sha256": a_hash,
                "ruan_signed_at": ack["ruan_signed_at"],
                "gaohui_signed_at": ack["gaohui_signed_at"],
                "signature_status": ack["signature_status"],
            }
        f["authorization"]["signature_binding_note"] = (
            "Contract binds the finalized wrapper and protocol byte hashes and the joint ack byte hash. "
            "P/W do not embed the ack hash to avoid a cyclic dependency."
        )
        f["finalization"] = {
            "prepared_by": "高辉侧",
            "prepared_at": args.prepared_at,
            "order_reference": "43_主B开发重试组长批复_20261119.md §三.1",
            "source_review_contract": review_name,
            "source_review_contract_sha256": sha256(src_path),
            "protocol_sha256": p_hash,
            "wrapper_sha256": w_hash,
            "ack_sha256": a_hash,
            "rehearsal": bool(args.rehearsal),
        }
        f["finalization_notes"] = contract_finalization_notes()

        # Guard against accidentally shipping REVIEW paths in lineage fields.
        for group, path in f["runtime_configs"].items():
            if "_REVIEW" in path:
                raise SystemExit(f"{review_name}: runtime_configs[{group}] still points to REVIEW")
        for key in ("path", "runtime_path", "confirmation_path"):
            if "_REVIEW" in f["training_delivery"][key]:
                raise SystemExit(f"{review_name}: training_delivery.{key} still points to REVIEW")

        write_json(final_path, f)
        results[label] = {
            "file": str(final_path),
            "name": final_path.name,
            "sha256": sha256(final_path),
            "scope": f["scope"],
            "flags": {"frozen": f["frozen"], "P2_allowed": f["P2_allowed"], "execution_allowed": f["execution_allowed"]},
        }

    meta = {
        "generated_at": args.prepared_at,
        "generated_by": "高辉侧 finalize_contracts.py",
        "remote_root": args.remote_root.rstrip("/"),
        "protocol": {"name": FINAL_PROTOCOL, "sha256": p_hash},
        "wrapper": {"name": FINAL_WRAPPER, "sha256": w_hash},
        "ack": {"name": FINAL_ACK, "sha256": a_hash, "ruan_signed_at": ack["ruan_signed_at"], "gaohui_signed_at": ack["gaohui_signed_at"]},
        "contracts": results,
        "rehearsal": bool(args.rehearsal),
        "checks": {
            "ack_signed_by_both": not args.rehearsal,
            "rehearsal_not_a_signature": bool(args.rehearsal),
            "ack_binds_current_pw": True,
            "official_test_sealed": True,
            "test_split_validation_only": True,
            "training_sources_18": True,
            "runtime_configs_8": True,
            "allowed_pairs_only_bind": True,
            "s0_mean_only_rule": True,
        },
        "next_step": "assemble_deploy_dir.py then deploy_mainB_retry.ps1; run read_contract preflight before training.",
    }
    write_json(out / "contracts_meta.json", meta)
    (out / "SHA256SUMS_CONTRACTS.txt").write_text(
        f"{p_hash}  {FINAL_PROTOCOL}\n{w_hash}  {FINAL_WRAPPER}\n{a_hash}  {FINAL_ACK}\n"
        f"{results['main']['sha256']}  {FINAL_MAIN}\n{results['derived']['sha256']}  {FINAL_DERIVED}\n",
        encoding="utf-8", newline="\n",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
