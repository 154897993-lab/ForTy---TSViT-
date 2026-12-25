#!/usr/bin/env python3
"""Build a rehearsal contract directory from the CAC REVIEW drafts.

All production paths are rewritten into the rehearsal root; the P and W bytes
stay identical so their hashes are the same as the final candidates.  The ack
is explicitly marked DRYRUN and must never be used for production.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "protocol_draft"
OUT = ROOT / "rehearsal"
REMOTE = "/root/autodl-tmp/paper1_forty_unet/cac_20261120/rehearsal/contracts"
TRAINING_ROOT = "/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1"

P_REVIEW = DRAFT / "pre3000_protocol_cac_20261120_REVIEW.json"
W_REVIEW = DRAFT / "P2_eval_wrapper_cac_20261120_REVIEW.json"
C_REVIEW = DRAFT / "P2_eval_contract_cac_20261120_v1_REVIEW.json"
D_REVIEW = DRAFT / "P2_derived_contract_cac_20261120_v1_REVIEW.json"

P_NAME = "pre3000_protocol_cac_20261120.json"
W_NAME = "P2_eval_wrapper_cac_20261120.json"
A_NAME = "joint_ack_DRYRUN.json"
CM_NAME = "P2_eval_contract_cac_20261120_v1.json"
CD_NAME = "P2_derived_contract_cac_20261120_v1.json"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"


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
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / P_NAME, load(P_REVIEW))
    dump(OUT / W_NAME, load(W_REVIEW))
    p_hash, w_hash = sha256(OUT / P_NAME), sha256(OUT / W_NAME)

    ack = {
        "content_frozen": True,
        "DRYRUN_NOT_A_SIGNATURE": True,
        "signature_status": "DRYRUN_REHEARSAL_ONLY",
        "ruan_consent": CONSENT,
        "gaohui_consent": CONSENT,
        "ruan_signed_at": "2026-11-20T16:00:00+08:00",
        "gaohui_signed_at": "2026-11-20T16:00:00+08:00",
        "documents": [
            {"role": "protocol", "file": P_NAME, "sha256": p_hash},
            {"role": "wrapper", "file": W_NAME, "sha256": w_hash},
        ],
    }
    dump(OUT / A_NAME, ack)
    a_hash = sha256(OUT / A_NAME)

    def rewrite(base: dict) -> dict:
        c = json.loads(json.dumps(base))
        c["execution_allowed"] = False
        c["training_source_root"] = TRAINING_ROOT
        c["runtime_configs"] = {group: f"{REMOTE}/{P_NAME}" for group in c["runtime_configs"]}
        c["training_delivery"] = {
            "path": f"{REMOTE}/{W_NAME}",
            "sha256": w_hash,
            "runtime_path": f"{REMOTE}/{P_NAME}",
            "runtime_sha256": p_hash,
            "confirmation_path": f"{REMOTE}/{A_NAME}",
            "confirmation_sha256": a_hash,
        }
        return c

    dump(OUT / CM_NAME, rewrite(load(C_REVIEW)))
    dump(OUT / CD_NAME, rewrite(load(D_REVIEW)))
    dump(OUT / "contracts_meta.json", {
        "rehearsal": True,
        "not_for_production": True,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "dryrun_ack_sha256": a_hash,
        "main_contract_sha256": sha256(OUT / CM_NAME),
        "derived_contract_sha256": sha256(OUT / CD_NAME),
        "training_root": TRAINING_ROOT,
    })
    print(json.dumps({
        "out": str(OUT),
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "dryrun_ack_sha256": a_hash,
        "main_contract_sha256": sha256(OUT / CM_NAME),
        "derived_contract_sha256": sha256(OUT / CD_NAME),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
