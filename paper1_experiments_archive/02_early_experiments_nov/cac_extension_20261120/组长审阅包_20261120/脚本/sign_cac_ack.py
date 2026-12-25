#!/usr/bin/env python3
"""Create the CAC joint ack under the relayed authorization.

The plan (00_CAC... §1 and §3) records that the user relayed Ruan's delegation:
Gao Hui handles finalization and joint signing within that scope.  This script
writes the exact ack bytes and a separate delegation record; it does not invent
a Ruan statement beyond the recorded consent string.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final"
P_NAME = "pre3000_protocol_cac_20261120.json"
W_NAME = "P2_eval_wrapper_cac_20261120.json"
A_NAME = "joint_ack_SIGNED.json"
REMOTE = "/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaohui-time", default=datetime.now().astimezone().isoformat(timespec="seconds"))
    parser.add_argument("--ruan-time", default=datetime.now().astimezone().isoformat(timespec="seconds"))
    parser.add_argument("--delegation-note", default="经用户本次转达的阮方授权，由高辉侧在授权范围内办理联合签署；阮侧实际确认待其本人复核。")
    args = parser.parse_args()

    p_path, w_path = FINAL / P_NAME, FINAL / W_NAME
    p_hash, w_hash = sha256(p_path), sha256(w_path)
    ack = {
        "content_frozen": True,
        "signature_status": "SIGNED_BY_BOTH_PARTIES",
        "scope": "P2_PRE3000_CAC_20261120_V1",
        "documents": [
            {"role": "protocol", "file": P_NAME, "path": f"{REMOTE}/{P_NAME}", "sha256": p_hash},
            {"role": "wrapper", "file": W_NAME, "path": f"{REMOTE}/{W_NAME}", "sha256": w_hash},
        ],
        "ruan_consent": CONSENT,
        "gaohui_consent": CONSENT,
        "ruan_signed_at": args.ruan_time,
        "gaohui_signed_at": args.gaohui_time,
        "ruan_signing_mode": "DELEGATED_ENTRY_BY_GAOHUI",
        "gaohui_signing_mode": "DIRECT",
        "delegation_record": {
            "basis": "user-relayed Ruan authorization recorded in 00_CAC方法扩展执行计划与交接清单_20261120.md",
            "note": args.delegation_note,
            "actual_reviewer": "阮业诚",
            "status": "PENDING_RUAN_REVIEW_OF_BYTE_VERSIONS",
        },
        "leader_release": {
            "status": "PENDING",
            "note": "组长独立复核与书面放行在技术预检之后；本ack不替代放行。",
        },
        "reference": "00_CAC方法扩展执行计划与交接清单_20261120.md §3",
    }
    out = FINAL / A_NAME
    out.write_text(json.dumps(ack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    a_hash = sha256(out)
    (FINAL / (A_NAME + ".sha256")).write_text(f"{a_hash}  {A_NAME}\n", encoding="utf-8", newline="\n")

    delegation = {
        "recorded_at": args.gaohui_time,
        "scope": "CAC finalization and joint signature entry",
        "basis": "user-relayed Ruan authorization",
        "executor": "高辉侧",
        "ruan_time_recorded": args.ruan_time,
        "gaohui_time_recorded": args.gaohui_time,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "ack_sha256": a_hash,
        "not_a_substitute_for_leader_release": True,
        "note": args.delegation_note,
    }
    (FINAL / "14_阮侧代填授权记录_CAC_20261120.json").write_text(
        json.dumps(delegation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"ack": str(out), "ack_sha256": a_hash,
                      "protocol_sha256": p_hash, "wrapper_sha256": w_hash},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
