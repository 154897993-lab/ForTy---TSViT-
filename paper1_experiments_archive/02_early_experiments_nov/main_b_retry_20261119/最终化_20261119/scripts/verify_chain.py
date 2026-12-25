#!/usr/bin/env python3
"""Static hash-chain verification for the main-B retry finalization.

This checks the files that will be deployed; it does not replace the server-side
read_contract preflight.  Use --stage pw before signatures and --stage full after
the signed ack and contracts exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

P = "pre3000_protocol_mainB_retry_30pct.json"
W = "P2_eval_wrapper_mainB_retry.json"
A = "joint_ack_SIGNED.json"
CM = "P2_eval_contract_mainB_retry_v3.json"
CD = "P2_derived_contract_mainB_retry_v3.json"
CONSENT = "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks: list[str] = []

    def check(self, name: str, condition: bool, detail="") -> None:
        self.checks.append(name)
        if condition:
            print(f"[PASS] {name}" + (f": {detail}" if detail else ""))
        else:
            self.failures.append(f"{name}: {detail}")
            print(f"[FAIL] {name}: {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("pw", "full"), default="full")
    parser.add_argument("--allow-rehearsal", action="store_true")
    parser.add_argument("--sums", default="SHA256SUMS.txt")
    args = parser.parse_args()
    d = args.dir
    c = Checker()

    p_path, w_path = d / P, d / W
    for path in (p_path, w_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")
    p, w = load(p_path), load(w_path)
    ph, wh = sha256(p_path), sha256(w_path)

    c.check("P.frozen", p.get("frozen") is True, str(p.get("frozen")))
    c.check("P.execution_allowed", p.get("execution_allowed") is True, str(p.get("execution_allowed")))
    c.check("P.version", p.get("version") == "P2_PRE3000_MAINB_RETRY_20261119_V1", str(p.get("version")))
    c.check("P.probability", p["clouds"]["settings"]["probability"] == 0.3, str(p["clouds"]["settings"]["probability"]))
    c.check("P.seeds", p.get("training_seeds") == [20261113, 20261114, 20261115], str(p.get("training_seeds")))
    c.check("P.official_test_sealed",
            p.get("official_test") == "SEALED" and p.get("test_allowed") is False and p.get("official_test_allowed") is False,
            f"{p.get('official_test')}/{p.get('test_allowed')}/{p.get('official_test_allowed')}")
    c.check("P.delivery_wrapper", Path(p["delivery"]["protocol"]).name == W, p["delivery"]["protocol"])
    c.check("P.delivery_scope", p["delivery"]["scope"] == w.get("scope"), f"{p['delivery']['scope']} / {w.get('scope')}")
    c.check("W.version", w.get("version") == "P2_PROVISIONAL_EVAL_WRAPPER_20261118", str(w.get("version")))
    c.check("W.frozen", w.get("frozen") is True, str(w.get("frozen")))
    c.check("W.P2_allowed", w.get("P2_allowed") is True, str(w.get("P2_allowed")))
    c.check("W.scope", w.get("scope") == p["delivery"]["scope"], str(w.get("scope")))
    c.check("P.training_block", p["training"]["betas"] == [0.9, 0.9999] and p["training"]["epochs"] == 100
            and p["training"]["batch_size"] == 32, json.dumps(p["training"], sort_keys=True))
    c.check("P.allowed_pairs", p["retry_plan"]["allowed_group_seed_pairs"] == [
        ["B_ind", 20261113], ["B_ind", 20261114], ["B_ind", 20261115]
    ], str(p["retry_plan"]["allowed_group_seed_pairs"]))
    c.check("P.retry_gate_43", p["retry_plan"]["retry_gate_43"]["minimum_mean_pp"] == {
        "S0": -1, "S1": 2, "S2": 2, "S3": 2
    } and p["retry_plan"]["retry_gate_43"]["require_all_strictly_positive"] == {
        "S0": False, "S1": True, "S2": True, "S3": True
    }, json.dumps(p["retry_plan"]["retry_gate_43"], sort_keys=True))
    c.check("P.no_review_lineage", "_REVIEW" not in p["delivery"]["protocol"], p["delivery"]["protocol"])

    if args.stage == "pw":
        print(json.dumps({"stage": "pw", "protocol_sha256": ph, "wrapper_sha256": wh,
                          "failures": c.failures}, ensure_ascii=False, indent=2))
        return 1 if c.failures else 0

    a_path = d / A
    cm_path, cd_path = d / CM, d / CD
    for path in (a_path, cm_path, cd_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")
    a, cm, cd = load(a_path), load(cm_path), load(cd_path)
    ah, cmh, cdh = sha256(a_path), sha256(cm_path), sha256(cd_path)

    c.check("A.content_frozen", a.get("content_frozen") is True, str(a.get("content_frozen")))
    if args.allow_rehearsal:
        c.check("A.rehearsal_marked", a.get("DRYRUN_NOT_A_SIGNATURE") is True, str(a.get("signature_status")))
    else:
        c.check("A.signed", a.get("signature_status") == "SIGNED_BY_BOTH_PARTIES" and not a.get("DRYRUN_NOT_A_SIGNATURE"),
                str(a.get("signature_status")))
        c.check("A.consents", a.get("ruan_consent") == CONSENT and a.get("gaohui_consent") == CONSENT,
                f"{a.get('ruan_consent')}/{a.get('gaohui_consent')}")
        c.check("A.times", bool(a.get("ruan_signed_at")) and bool(a.get("gaohui_signed_at")),
                f"{a.get('ruan_signed_at')}/{a.get('gaohui_signed_at')}")
    docs = {x.get("role"): x for x in a.get("documents", [])}
    c.check("A.documents", set(docs) == {"protocol", "wrapper"}, str(set(docs)))
    c.check("A.binds_P", docs.get("protocol", {}).get("sha256") == ph, docs.get("protocol", {}).get("sha256", ""))
    c.check("A.binds_W", docs.get("wrapper", {}).get("sha256") == wh, docs.get("wrapper", {}).get("sha256", ""))
    c.check("A.scope", a.get("intended_scope") == p["delivery"]["scope"], str(a.get("intended_scope")))

    for label, contract, chash in (("main", cm, cmh), ("derived", cd, cdh)):
        c.check(f"C.{label}.version", contract.get("version") == "ruan-fixed-eval-v2.2-p2-lineage-20261118",
                str(contract.get("version")))
        c.check(f"C.{label}.frozen", contract.get("frozen") is True and contract.get("P2_allowed") is True,
                f"{contract.get('frozen')}/{contract.get('P2_allowed')}")
        c.check(f"C.{label}.split", contract.get("split") == "validation" and contract.get("official_test_allowed") is False,
                f"{contract.get('split')}/{contract.get('official_test_allowed')}")
        c.check(f"C.{label}.stage", contract.get("stage") == "p2_pre3000_atomic10_review_v1_20261118",
                str(contract.get("stage")))
        c.check(f"C.{label}.training_sources", len(contract.get("training_sources", {})) == 18,
                str(len(contract.get("training_sources", {}))))
        c.check(f"C.{label}.runtime_configs",
                set(contract.get("runtime_configs", {})) == {"A", "D", "B_ind", "B_ind_D", "B_ovl", "B_ovl_D", "G", "B_mul"}
                and all(Path(v).name == P for v in contract["runtime_configs"].values()),
                json.dumps(contract.get("runtime_configs", {}), sort_keys=True))
        td = contract.get("training_delivery", {})
        c.check(f"C.{label}.lineage",
                Path(td.get("path", "")).name == W and td.get("sha256") == wh
                and Path(td.get("runtime_path", "")).name == P and td.get("runtime_sha256") == ph
                and Path(td.get("confirmation_path", "")).name == A and td.get("confirmation_sha256") == ah,
                json.dumps(td, sort_keys=True))
        c.check(f"C.{label}.settings", contract.get("confirmed_training_settings") == p["training"],
                "settings equal protocol")
        c.check(f"C.{label}.gate", contract.get("rules", {}).get("retry_gate_43") == p["retry_plan"]["retry_gate_43"],
                "retry gate equal protocol")
        c.check(f"C.{label}.S0_rule",
                "S0 只判均值" in contract.get("completion_rule", "") or "S0只判均值" in contract.get("completion_rule", ""),
                contract.get("completion_rule", ""))
        c.check(f"C.{label}.no_review_lineage",
                all("_REVIEW" not in td.get(k, "") for k in ("path", "runtime_path", "confirmation_path"))
                and all("_REVIEW" not in v for v in contract["runtime_configs"].values()),
                "lineage paths final")
        if not args.allow_rehearsal:
            c.check(f"C.{label}.signed", contract.get("authorization", {}).get("signed") is True,
                    str(contract.get("authorization", {}).get("signed")))
            c.check(f"C.{label}.ack_ref",
                    contract.get("authorization", {}).get("joint_confirmation_ref", {}).get("sha256") == ah,
                    contract.get("authorization", {}).get("joint_confirmation_ref", {}).get("sha256", ""))

    if args.sums:
        sums_path = d / args.sums
        if sums_path.is_file():
            bad = []
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                digest, name = line.split(None, 1)
                name = name.strip()
                file_path = d / name
                if not file_path.is_file() or sha256(file_path) != digest.lower():
                    bad.append(name)
            c.check("SHA256SUMS", not bad, str(bad))
        else:
            c.check("SHA256SUMS", False, f"missing {sums_path}")

    print(json.dumps({
        "stage": "full",
        "protocol_sha256": ph,
        "wrapper_sha256": wh,
        "ack_sha256": ah,
        "main_contract_sha256": cmh,
        "derived_contract_sha256": cdh,
        "failures": c.failures,
    }, ensure_ascii=False, indent=2))
    return 1 if c.failures else 0


if __name__ == "__main__":
    sys.exit(main())
