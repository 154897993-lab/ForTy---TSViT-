#!/usr/bin/env python3
"""Turn joint_ack_TO_SIGN.json into joint_ack_SIGNED.json with real records.

Only run this after both parties have actually supplied their consent and real
timestamps.  The script refuses placeholder values, verifies that the P/W bytes
still match the template, and records the ack hash.

Dry-run mode is for rehearsal only and writes a clearly marked file that
finalize_contracts.py will refuse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"
DEFAULT_CANDIDATE = Path(r"D:\zzzzz\Chong\第二周\项目工作区\计划\主B开发重试_20261119\最终化_20261119\candidate")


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


def parse_time(name: str, value: str) -> datetime:
    if not value or value in {"PENDING", "DRYRUN"}:
        raise SystemExit(f"{name} must be a real ISO-8601 timestamp with timezone")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"{name} is not valid ISO-8601: {value}") from exc
    if parsed.tzinfo is None:
        raise SystemExit(f"{name} must include a timezone offset")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_CANDIDATE / "joint_ack_TO_SIGN.json")
    parser.add_argument("--doc-dir", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_CANDIDATE / "joint_ack_SIGNED.json")
    parser.add_argument("--ruan-consent", required=True)
    parser.add_argument("--gaohui-consent", required=True)
    parser.add_argument("--ruan-signed-at", required=True)
    parser.add_argument("--gaohui-signed-at", required=True)
    parser.add_argument("--leader-time", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ack = load_json(args.template)
    if ack.get("content_frozen") is not True:
        raise SystemExit("Template content_frozen must be true")
    if ack.get("signature_status") != "AWAITING_BOTH_SIGNATURES":
        raise SystemExit("Template is not awaiting signatures")
    for key in ("ruan_consent", "gaohui_consent"):
        if ack.get(key) != "PENDING":
            raise SystemExit(f"Template {key} is not PENDING")
    for key in ("ruan_signed_at", "gaohui_signed_at"):
        if ack.get(key) is not None:
            raise SystemExit(f"Template {key} is not empty")
    if args.ruan_consent != CONSENT or args.gaohui_consent != CONSENT:
        raise SystemExit("Consent strings must be the exact frozen string")
    if args.dry_run:
        ruan_at = parse_time("ruan_signed_at", args.ruan_signed_at)
        gaohui_at = parse_time("gaohui_signed_at", args.gaohui_signed_at)
    else:
        ruan_at = parse_time("ruan_signed_at", args.ruan_signed_at)
        gaohui_at = parse_time("gaohui_signed_at", args.gaohui_signed_at)

    meta_path = args.template.parent / "finalization_meta.json"
    if meta_path.is_file():
        prepared_at = datetime.fromisoformat(load_json(meta_path)["generated_at"])
        if prepared_at.tzinfo is None:
            raise SystemExit("finalization_meta.generated_at must include timezone")
        if ruan_at < prepared_at or gaohui_at < prepared_at:
            raise SystemExit("Signature time precedes P/W finalization time")

    docs = ack.get("documents", [])
    if len(docs) != 2 or {doc.get("role") for doc in docs} != {"protocol", "wrapper"}:
        raise SystemExit("Template must contain exactly protocol and wrapper documents")
    for doc in docs:
        local = args.doc_dir / doc["local_name"]
        if not local.is_file():
            raise SystemExit(f"Missing local document: {local}")
        actual = sha256(local)
        if actual != doc["sha256"]:
            raise SystemExit(f"Document byte drift: {doc['local_name']}")
        if not doc.get("path", "").endswith("/" + doc["local_name"]):
            raise SystemExit(f"Remote path does not end in local name: {doc['local_name']}")

    signed = json.loads(json.dumps(ack))
    signed["ruan_consent"] = args.ruan_consent
    signed["gaohui_consent"] = args.gaohui_consent
    signed["ruan_signed_at"] = args.ruan_signed_at
    signed["gaohui_signed_at"] = args.gaohui_signed_at
    if args.leader_time:
        signed["leader_written_approval"]["time"] = args.leader_time
    if args.dry_run:
        signed["signature_status"] = "DRYRUN_NOT_A_SIGNATURE"
        signed["DRYRUN_NOT_A_SIGNATURE"] = True
        signed["note"] = "DRY-RUN ONLY. This file is not a signature and must never be deployed or used to finalize contracts."
    else:
        signed["signature_status"] = "SIGNED_BY_BOTH_PARTIES"
        signed["note"] = (
            "Joint acknowledgement signed by both parties. The ack binds the exact P/W byte hashes above. "
            "The ack hash is embedded in the two final evaluation contracts; P/W do not embed the ack hash to avoid a cyclic dependency."
        )

    out = args.out
    if args.dry_run and out.name == "joint_ack_SIGNED.json":
        out = out.with_name("joint_ack_DRYRUN.json")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force only after an explicit decision")
    write_json(out, signed)
    ack_hash = sha256(out)
    if not args.dry_run:
        (out.parent / "joint_ack_SIGNED.sha256").write_text(
            f"{ack_hash}  {out.name}\n", encoding="utf-8", newline="\n"
        )
    print(json.dumps({
        "ack": str(out),
        "ack_sha256": ack_hash,
        "signature_status": signed["signature_status"],
        "ruan_signed_at": signed["ruan_signed_at"],
        "gaohui_signed_at": signed["gaohui_signed_at"],
        "not_a_signature": bool(args.dry_run),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
