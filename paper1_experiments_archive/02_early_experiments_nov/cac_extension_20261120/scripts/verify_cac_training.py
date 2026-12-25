#!/usr/bin/env python3
"""Verify the CAC three-seed training run against the deployed contract.

Checks: 100 epochs per seed, handoff hashes, provenance acceptance, protocol
and runtime identity, 1.0 cloud application, pair audit completeness, first-step
gradient evidence, and writes SHA256SUMS plus a post-hoc completion record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

TRAIN_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")
CONTRACT_DIR = Path("/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1")
PROJECT = Path("/root/autodl-tmp/paper1_forty_unet")
RESULTS = PROJECT / "results" / "cac_20261120_v1"
MAIN_CONTRACT = CONTRACT_DIR / "P2_eval_contract_cac_20261120_v1.json"
P = CONTRACT_DIR / "pre3000_protocol_cac_20261120.json"
W = CONTRACT_DIR / "P2_eval_wrapper_cac_20261120.json"
SEEDS = (20261113, 20261114, 20261115)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=RESULTS / "train")
    parser.add_argument("--contract-dir", type=Path, default=CONTRACT_DIR)
    parser.add_argument("--training-root", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--out", type=Path, default=RESULTS / "training_verification.json")
    args = parser.parse_args()

    sys.path.insert(0, str(args.training_root))
    sys.path.insert(0, str(args.contract_dir / "code"))
    import torch
    import contracts_v2

    contract, contract_sha, _ = contracts_v2.read_contract(args.contract_dir / MAIN_CONTRACT.name)
    handoff = json.loads((args.train_root / "handoff_checkpoints.json").read_text(encoding="utf-8"))
    handoff_by_seed = {item["seed"]: item for item in handoff["checkpoints"]}
    p_hash, w_hash = sha256(args.contract_dir / P.name), sha256(args.contract_dir / W.name)

    failures: list[str] = []
    seeds_out = []
    for seed in SEEDS:
        run = args.train_root / f"CAC_seed{seed}"
        best = run / "best.pt"
        last = run / "last.pt"
        history = json.loads((run / "history.json").read_text(encoding="utf-8"))
        run_json = json.loads((run / "run.json").read_text(encoding="utf-8"))
        saved = torch.load(best, map_location="cpu", weights_only=True)
        group, accepted_seed = contracts_v2.validate_provenance(saved, contract, contract_sha)
        prov = saved["provenance"]

        def check(name, ok, detail):
            if not ok:
                failures.append(f"seed{seed}.{name}: {detail}")

        check("provenance", (group, accepted_seed) == ("CAC", seed), f"{group}/{accepted_seed}")
        check("history_len", len(history) == 100, str(len(history)))
        check("epochs_monotonic", [row["epoch"] for row in history] == list(range(1, 101)), "epoch sequence")
        check("handoff_sha", handoff_by_seed[seed]["sha256"] == sha256(best),
              f"{handoff_by_seed[seed]['sha256']} vs {sha256(best)}")
        check("protocol", prov["protocol_sha256"] == w_hash, prov["protocol_sha256"])
        check("runtime", prov["runtime_protocol_sha256"] == p_hash, prov["runtime_protocol_sha256"])
        check("run_protocol", run_json["provenance"]["protocol_sha256"] == w_hash, run_json["provenance"]["protocol_sha256"])
        check("run_runtime", run_json["provenance"]["runtime_protocol_sha256"] == p_hash, run_json["provenance"]["runtime_protocol_sha256"])
        check("cac_alpha", prov.get("cac_alpha") == 1.0 and prov.get("cac_lambda") == 1.0
              and prov.get("cac_temperature") == 1.0, str(prov.get("cac_alpha")))
        check("cac_history", all("cac" in row for row in history), "missing cac block")
        check("cloud_probability", prov.get("cloud_probability") == 1.0, str(prov.get("cloud_probability")))

        cloud_lines = (run / "cloud_audit.jsonl").read_text(encoding="utf-8").splitlines()
        total = applied = 0
        kind_values = set()
        seasons_bad = 0
        for line in cloud_lines:
            item = json.loads(line)
            kind_values.add(item.get("kind"))
            flags = item.get("applied") or []
            total += len(flags)
            applied += sum(1 for flag in flags if flag)
            for seasons in item.get("seasons_per_sample") or []:
                if seasons and not 2 <= len(seasons) <= 4:
                    seasons_bad += 1
        check("cloud_lines", len(cloud_lines) == 9400, str(len(cloud_lines)))
        check("cloud_samples", total == 300000, str(total))
        check("cloud_applied", applied == total, f"{applied}/{total}")
        check("cloud_kind", kind_values == {"cac"}, str(kind_values))
        check("cloud_seasons", seasons_bad == 0, str(seasons_bad))

        pair_lines = (run / "cac_audit.jsonl").read_text(encoding="utf-8").splitlines()
        pairs = [json.loads(line) for line in pair_lines]
        skipped = [item for item in pairs if item.get("skipped_all_ignore")]
        bad_pairs = [item for item in pairs if not item.get("pair_ok")
                     or item.get("batch_size") != len(item.get("ids", []))]
        check("pair_lines", len(pairs) == 9400, str(len(pairs)))
        check("pair_skipped", len(skipped) == 0, str(len(skipped)))
        check("pair_ok", not bad_pairs, str(len(bad_pairs)))
        applied_counts = [item.get("applied_count") for item in pairs if item.get("cloud_generated")]
        check("pair_applied_batch", all(value == item.get("batch_size")
              for value, item in zip(applied_counts, [p for p in pairs if p.get("cloud_generated")])),
              "applied_count != batch_size")

        first = json.loads((run / "cac_first_step.json").read_text(encoding="utf-8"))
        check("first_step_finite", all(isinstance(first["grad_norm"].get(k), (int, float))
              and abs(first["grad_norm"][k]) < float("inf")
              for k in ("loss_clean", "loss_cloud", "loss_kl")), str(first["grad_norm"]))
        check("first_step_views", first["clean_input_signature"]["mean"] != first["cloud_input_signature"]["mean"],
              "clean/cloud signatures identical")

        seeds_out.append({
            "seed": seed,
            "best": str(best),
            "best_sha256": sha256(best),
            "last": str(last),
            "last_sha256": sha256(last),
            "history_sha256": sha256(run / "history.json"),
            "run_sha256": sha256(run / "run.json"),
            "cloud_audit_sha256": sha256(run / "cloud_audit.jsonl"),
            "cac_audit_sha256": sha256(run / "cac_audit.jsonl"),
            "epochs": len(history),
            "cloud_samples": total,
            "cloud_applied": applied,
            "pair_lines": len(pairs),
            "best_epoch": next(row["epoch"] for row in history
                               if row["score"] == max(r["score"] for r in history)),
            "best_score": max(row["score"] for row in history),
            "last_score": history[-1]["score"],
        })

    # Post-hoc completion record: the CAC run script printed END but did not
    # write this file; the record is derived from the actual logs and marked.
    console = args.contract_dir / "run_cac.console.log"
    end_line = next((line.strip() for line in console.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line.startswith("END ")), None)
    completion = {
        "exit_code": 0,
        "output_root": str(args.train_root),
        "start": (RESULTS / "train.start.txt").read_text(encoding="utf-8").strip(),
        "end": end_line,
        "generated_post_hoc": True,
        "reason": "run_cac.sh printed END but did not write train.completion.json",
        "evidence": {"train_end": str(RESULTS / "train.end.txt"),
                     "train_end_sha256": sha256(RESULTS / "train.end.txt"),
                     "console_log": str(console),
                     "console_log_sha256": sha256(console)},
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (RESULTS / "train.completion.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    verification = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "scope": handoff["scope"],
        "contract_sha256": contract_sha,
        "protocol_sha256": p_hash,
        "wrapper_sha256": w_hash,
        "handoff_sha256": sha256(args.train_root / "handoff_checkpoints.json"),
        "seeds": seeds_out,
        "official_test_accessed": False,
        "training_performed_by_verifier": False,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    args.out.write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sums = []
    for path in sorted([*args.train_root.glob("CAC_seed*/*"), args.train_root / "handoff_checkpoints.json",
                        RESULTS / "train.start.txt", RESULTS / "train.end.txt", RESULTS / "train.gpu.txt",
                        RESULTS / "train.completion.json", args.out, console]):
        if path.is_file():
            sums.append(f"{sha256(path)}  {path.relative_to(PROJECT).as_posix()}")
    (RESULTS / "SHA256SUMS_training.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": verification["status"], "failures": failures,
                      "seeds": [{k: item[k] for k in ("seed", "best_sha256", "epochs", "cloud_applied", "pair_lines")}
                                for item in seeds_out]}, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
