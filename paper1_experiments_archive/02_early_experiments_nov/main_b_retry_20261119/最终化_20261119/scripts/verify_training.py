#!/usr/bin/env python3
"""Verify the completed B_ind x3 training against the final contract.

Read-only.  Checks:
  * handoff_checkpoints.json and actual best/last SHA256
  * history length and best-eight-class-macro-F1 epoch
  * validate_provenance on every best.pt
  * full cloud_audit applied fraction (300,000 sample-rounds expected per seed)

Run on the server with the contract code on sys.path.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

CONTRACT_DIR = Path("/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1")
TRAIN = Path("/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train")
SEEDS = (20261113, 20261114, 20261115)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    sys.path.insert(0, str(CONTRACT_DIR / "code"))
    import torch
    from contracts_v2 import read_contract, validate_provenance

    contract, contract_sha, _ = read_contract(CONTRACT_DIR / "P2_eval_contract_mainB_retry_v3.json")
    handoff = json.loads((TRAIN / "handoff_checkpoints.json").read_text(encoding="utf-8"))
    by_seed = {int(item["seed"]): item for item in handoff["checkpoints"]}
    results = []
    failures = []

    for seed in SEEDS:
        d = TRAIN / f"B_ind_seed{seed}"
        history = json.loads((d / "history.json").read_text(encoding="utf-8"))
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        best_path, last_path = d / "best.pt", d / "last.pt"
        best_sha, last_sha = sha256(best_path), sha256(last_path)
        selected = max(range(len(history)), key=lambda i: history[i]["score"])
        forest = max(history[i]["validation_clean"]["whole"]["forest_macro_f1"] for i in range(len(history)))
        record = by_seed.get(seed)
        handoff_ok = bool(record) and record.get("sha256") == best_sha

        saved = torch.load(best_path, map_location="cpu", weights_only=True)
        try:
            group, got_seed = validate_provenance(saved, contract, contract_sha)
            provenance_ok, provenance_detail = True, f"{group}/{got_seed}"
        except Exception as exc:
            provenance_ok, provenance_detail = False, f"{type(exc).__name__}: {exc}"
            failures.append(f"seed{seed} provenance: {provenance_detail}")

        total = applied = lines = 0
        with (d / "cloud_audit.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                lines += 1
                item = json.loads(line)
                values = item.get("applied")
                if isinstance(values, list):
                    total += len(values)
                    applied += sum(bool(v) for v in values)
        fraction = applied / total if total else None
        if not handoff_ok:
            failures.append(f"seed{seed} handoff sha mismatch")
        if not provenance_ok:
            failures.append(f"seed{seed} provenance failed")
        if len(history) != 100:
            failures.append(f"seed{seed} history length {len(history)}")

        results.append({
            "seed": seed,
            "history_len": len(history),
            "last_history_epoch": history[-1].get("epoch") if history else None,
            "best_selected_score": history[selected]["score"],
            "best_macro_f1": history[selected]["validation_clean"]["whole"]["macro_f1"],
            "best_macro_f1_epoch": selected + 1,
            "best_forest_macro_f1": history[selected]["validation_clean"]["whole"]["forest_macro_f1"],
            "max_forest_macro_f1_in_history": forest,
            "best_sha256": best_sha,
            "last_sha256": last_sha,
            "handoff_sha_match": handoff_ok,
            "provenance_ok": provenance_ok,
            "provenance_detail": provenance_detail,
            "run_protocol_sha256": run.get("provenance", {}).get("protocol_sha256"),
            "run_runtime_protocol_sha256": run.get("provenance", {}).get("runtime_protocol_sha256"),
            "run_scope": run.get("provenance", {}).get("scope"),
            "cloud_audit_lines": lines,
            "cloud_applied_samples": applied,
            "cloud_total_samples": total,
            "cloud_applied_fraction": fraction,
        })

    print(json.dumps({
        "contract_sha256": contract_sha,
        "handoff": str(TRAIN / "handoff_checkpoints.json"),
        "seeds": results,
        "failures": failures,
    }, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
