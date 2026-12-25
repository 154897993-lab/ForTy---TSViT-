#!/usr/bin/env python3
"""Create the joint acknowledgement template that binds final P/W byte hashes.

This is the bridge between step 1 (finalize P/W) and step 3 (both parties sign).
It deliberately leaves every signature field empty.  sign_ack.py turns this file
into joint_ack_SIGNED.json only when both real consent texts and timestamps are
supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

FINAL_PROTOCOL = "pre3000_protocol_mainB_retry_30pct.json"
FINAL_WRAPPER = "P2_eval_wrapper_mainB_retry.json"
TEMPLATE = "joint_ack_TO_SIGN.json"
LEADER_43 = "43_主B开发重试组长批复_20261119.md"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"

DEFAULT_REMOTE_ROOT = "/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1"
DEFAULT_CANDIDATE = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")
DEFAULT_REVIEW = Path(r"D:\zzzzz\Chong\第二周\阮\第三批交付\给高辉_主B重试43号确认包_20261119_v2\合同")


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--leader-time", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p_path = args.candidate / FINAL_PROTOCOL
    w_path = args.candidate / FINAL_WRAPPER
    for path in (p_path, w_path):
        if not path.is_file():
            raise SystemExit(f"Missing finalized file: {path}")

    p, w = load_json(p_path), load_json(w_path)
    if p.get("frozen") is not True or p.get("official_test_allowed") is not False:
        raise SystemExit("Protocol is not in finalized state")
    if p.get("execution_allowed") is not True:
        raise SystemExit("Protocol execution_allowed is not true")
    if w.get("frozen") is not True or w.get("P2_allowed") is not True:
        raise SystemExit("Wrapper is not in finalized state")
    if w.get("version") != "P2_PROVISIONAL_EVAL_WRAPPER_20261118":
        raise SystemExit("Wrapper version drifted")
    if Path(p["delivery"]["protocol"]).name != FINAL_WRAPPER:
        raise SystemExit("Protocol does not point to the final wrapper")
    if p["delivery"]["scope"] != w["scope"]:
        raise SystemExit("Scope mismatch")

    p_hash, w_hash = sha256(p_path), sha256(w_path)
    if p.get("authorization", {}).get("joint_confirmation_sha256") is not None:
        raise SystemExit("P unexpectedly embeds an ack hash")
    if w.get("authorization", {}).get("joint_confirmation_sha256") is not None:
        raise SystemExit("W unexpectedly embeds an ack hash")

    review_template = args.review / "joint_ack_TEMPLATE_NOT_SIGNED.json"
    base = load_json(review_template)
    leader_path = args.review / LEADER_43
    if not leader_path.is_file():
        raise SystemExit(f"Missing leader approval: {leader_path}")
    if base["leader_written_approval"]["sha256"] != sha256(leader_path):
        raise SystemExit("Leader approval hash mismatch")

    ack = {
        "version": "MAINB_RETRY_JOINT_ACK_20261119_V1",
        "content_frozen": True,
        "signature_status": "AWAITING_BOTH_SIGNATURES",
        "ruan_consent": "PENDING",
        "gaohui_consent": "PENDING",
        "ruan_signed_at": None,
        "gaohui_signed_at": None,
        "leader_written_approval": dict(base["leader_written_approval"]),
        "intended_scope": p["delivery"]["scope"],
        "documents": [
            {
                "role": "wrapper",
                "path": remote(args.remote_root, FINAL_WRAPPER),
                "local_name": FINAL_WRAPPER,
                "sha256": w_hash,
            },
            {
                "role": "protocol",
                "path": remote(args.remote_root, FINAL_PROTOCOL),
                "local_name": FINAL_PROTOCOL,
                "sha256": p_hash,
            },
        ],
        "review_documents": base["review_documents"],
        "signature_instructions": {
            "consent_string_exact": CONSENT,
            "required_fields": [
                "ruan_consent",
                "gaohui_consent",
                "ruan_signed_at (ISO-8601 with timezone)",
                "gaohui_signed_at (ISO-8601 with timezone)",
            ],
            "rule": "No P/W byte may change after this template's hashes are signed. If a byte changes, regenerate P/W, this template, and the ack.",
            "command": "python sign_ack.py --template joint_ack_TO_SIGN.json --out joint_ack_SIGNED.json --ruan-consent <exact> --ruan-signed-at <ISO> --gaohui-consent <exact> --gaohui-signed-at <ISO>",
        },
        "finalization_notes": p.get("finalization_notes", []),
        "note": "TO_SIGN template. It is not a signature. Both real times must be later than P/W finalization and earlier than launch. The ack hash is embedded in the two final contracts, not in P/W, to avoid a cyclic hash dependency.",
    }
    ack["leader_written_approval"]["time"] = args.leader_time

    out = args.candidate / TEMPLATE
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force only after an explicit decision")
    write_json(out, ack)
    ack_hash = sha256(out)
    (args.candidate / "SHA256SUMS_PW_ACK_TEMPLATE.txt").write_text(
        f"{p_hash}  {FINAL_PROTOCOL}\n{w_hash}  {FINAL_WRAPPER}\n{ack_hash}  {TEMPLATE}\n",
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({
        "template": str(out),
        "template_sha256": ack_hash,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "signature_status": ack["signature_status"],
        "not_a_signature": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
