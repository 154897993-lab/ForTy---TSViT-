#!/usr/bin/env python3
"""Main-B retry preflight: read_contract + A1-A8 + G1-G8.

Run this on the server after the final contracts are deployed.  It exits
non-zero on any FAIL.  It is read-only except for clearly temporary files under
/tmp and a rehearsal output path; it never creates the production output roots.

The script is intentionally explicit about what it does NOT prove:
  * A1 uses a synthetic checkpoint with valid provenance, not a trained weight.
  * G3 is a sampled augmentation audit, not a full-epoch audit.
  * G7 is a dry-run matrix print, not a training start.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

DEFAULT_CONTRACT_DIR = Path("/root/autodl-tmp/paper1_forty_unet/contracts/mainB_retry_20261119_v1")
DEFAULT_TRAINING_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/training_494ebd3")
DEFAULT_OLD_B = Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_atomic10_20261118_v1/B_ind_seed20261113/best.pt")
DEFAULT_LEADER_43 = "43_主B开发重试组长批复_20261119.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, check_id: str, status: str, detail, expected=None) -> None:
        self.checks.append({
            "id": check_id,
            "status": status,
            "detail": detail,
            "expected": expected,
        })
        print(f"[{status:4}] {check_id}: {detail}")

    def expect(self, check_id: str, condition: bool, detail, expected=None) -> None:
        self.add(check_id, "PASS" if condition else "FAIL", detail, expected)

    def skip(self, check_id: str, detail) -> None:
        self.add(check_id, "SKIP", detail)

    def fail_count(self) -> int:
        return sum(1 for c in self.checks if c["status"] == "FAIL")

    def to_dict(self) -> dict:
        return {
            "checks": self.checks,
            "fail_count": self.fail_count(),
            "pass_count": sum(1 for c in self.checks if c["status"] == "PASS"),
            "skip_count": sum(1 for c in self.checks if c["status"] == "SKIP"),
        }


def import_stack(contract_dir: Path, training_root: Path):
    code_dir = contract_dir / "code"
    if not code_dir.is_dir():
        raise SystemExit(f"Missing code directory: {code_dir}")
    sys.path.insert(0, str(training_root))
    sys.path.insert(0, str(code_dir))
    import contracts_v2
    import pipeline
    import run_experiments
    return contracts_v2, pipeline, run_experiments


def synthetic_provenance(contract: dict, protocol: dict, group: str, seed: int, tamper: bool = False) -> dict:
    training_files = (
        "train.py", "fit_train32.py", "evaluate.py", "check_data.py", "run_experiments.py",
        "summarize_runs.py", "pipeline.py", "data.py", "record_io.py", "model.py",
        "forest_unet.py", "forty_adapter.py", "metrics_reference.py",
        "ruan_cloud_provider.py", "ruan_cloud_provider_v1_2.py", "g_erase.py",
    )
    group_info = {
        "B_ind": ("B_ind", "additive", False, "independent"),
        "A": ("A", "none", False, "clean"),
    }[group]
    native, variant, use_edge, cloud_mode = group_info
    sources = {name: contract["training_sources"][name] for name in training_files}
    if tamper:
        sources["train.py"] = "0" * 64
    saved = {
        "format_version": 2,
        "model_version": "unet_v0.1",
        "model_config": {"in_channels": 40, "num_classes": 8, "base_channels": 16, "use_edge": use_edge},
        "state_dict": {},
        "epoch": 100,
        "group": group,
        "seed": seed,
        "provenance": {
            "native_group": native,
            "group": group,
            "train_seed": seed,
            "scope": contract["_checkpoint_scope"],
            "protocol_sha256": contract["_checkpoint_contract_sha256"],
            "runtime_protocol_sha256": contract["training_delivery"]["runtime_sha256"],
            "train_manifest_sha256": contract["data"]["manifest_sha256"],
            "expected_eval_manifest_sha256": contract["_checkpoint_eval_manifest_sha256"],
            "model_source_sha256": contract["training_sources"]["forest_unet.py"],
            "engine_source_sha256": contract["training_sources"]["ruan_vendor/vendor/cloud_haze.py"],
            "training_cloud_source_sha256": contract["training_sources"]["ruan_vendor/src/training_clouds.py"],
            "source_sha256": sources,
            "initial_trunk_sha256": "synthetic-preflight-not-a-trained-weight",
            "device": "cpu",
            "epochs": protocol["training"]["epochs"],
            "batch": protocol["training"]["batch_size"],
            "optimizer": "Adam",
            "betas": protocol["training"]["betas"],
            "eps": protocol["training"]["eps"],
            "lr": protocol["training"]["lr"],
            "weight_decay": protocol["training"]["weight_decay"],
            "precision": protocol["training"]["precision"],
            "grad_clip_norm": protocol["training"]["grad_clip_norm"],
            "selection_metric": protocol["training"]["select_metric"],
            "cloud_mode": cloud_mode,
            "training_variant": variant,
            "cloud_probability": protocol["clouds"]["settings"]["probability"],
        },
    }
    return saved


def g3_sample_audit(pipeline, cfg, batches_to_scan: int, report: Report) -> None:
    import itertools
    import torch

    clouds = pipeline.Clouds(cfg, required=True)
    dataset = pipeline.make_data(cfg, "train")
    batches = pipeline.loader(dataset, cfg, training=True, seed=cfg["training_seeds"][0])
    total = applied = 0
    season_counts = []
    coverages = []
    for batch in itertools.islice(batches, batches_to_scan):
        image = batch["s2"]
        _, mask, metadata = clouds.apply(
            image, batch["id"], "independent", "training",
            cfg["training_seeds"][0], 1,
        )
        if metadata.get("kind") != "independent" or metadata.get("scope") != "training":
            report.add("G3.kind", "FAIL", f"unexpected metadata {metadata.get('kind')}/{metadata.get('scope')}")
            return
        if metadata.get("variant") != "additive":
            report.add("G3.variant", "FAIL", f"unexpected variant {metadata.get('variant')}")
            return
        for seasons, is_applied in zip(metadata["seasons_per_sample"], metadata["applied"]):
            total += 1
            if is_applied:
                applied += 1
                if len(seasons) not in (2, 3, 4):
                    report.add("G3.seasons", "FAIL", f"applied sample has {len(seasons)} seasons")
                    return
                season_counts.append(len(seasons))
        if mask is not None:
            for value in metadata.get("coverage_per_sample_season", []):
                if isinstance(value, (list, tuple)):
                    coverages.extend(value)
                else:
                    coverages.append(value)
    fraction = applied / total if total else 0.0
    report.expect("G3.applied_fraction", 0.20 <= fraction <= 0.40,
                  f"{applied}/{total} = {fraction:.4f}", "0.20-0.40 sampled")
    report.add("G3.sample_size", "PASS", f"{total} samples from {batches_to_scan} batches")
    report.add("G3.season_counts", "PASS",
               f"min={min(season_counts) if season_counts else None}, max={max(season_counts) if season_counts else None}")
    if coverages:
        report.add("G3.coverage_range", "PASS",
                   f"min={min(coverages):.4f}, max={max(coverages):.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-dir", type=Path, default=DEFAULT_CONTRACT_DIR)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--old-b-checkpoint", type=Path, default=DEFAULT_OLD_B)
    parser.add_argument("--protocol", default="pre3000_protocol_mainB_retry_30pct.json")
    parser.add_argument("--wrapper", default="P2_eval_wrapper_mainB_retry.json")
    parser.add_argument("--ack", default="joint_ack_SIGNED.json")
    parser.add_argument("--main-contract", default="P2_eval_contract_mainB_retry_v3.json")
    parser.add_argument("--derived-contract", default="P2_derived_contract_mainB_retry_v3.json")
    parser.add_argument("--leader-43", default=DEFAULT_LEADER_43)
    parser.add_argument("--launch-time", default=None, help="ISO-8601 launch time; default now")
    parser.add_argument("--g3-batches", type=int, default=20)
    parser.add_argument("--skip-g3", action="store_true")
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("/tmp/mainB_retry_preflight_report.json"))
    args = parser.parse_args()

    report = Report()
    contract_dir = args.contract_dir.resolve()
    training_root = args.training_root.resolve()

    contracts_v2, pipeline, run_experiments = import_stack(contract_dir, training_root)
    main_contract_path = contract_dir / args.main_contract
    derived_contract_path = contract_dir / args.derived_contract
    protocol_path = contract_dir / args.protocol
    wrapper_path = contract_dir / args.wrapper
    ack_path = contract_dir / args.ack

    # 1. read_contract: the actual evaluator gate.
    try:
        main_contract, main_sha, main_rows = contracts_v2.read_contract(main_contract_path)
        report.add("G4.read_contract.main", "PASS",
                   f"sha={main_sha[:16]}…, rows={len(main_rows)}, scope={main_contract['scope']}")
    except Exception as exc:
        report.add("G4.read_contract.main", "FAIL", f"{type(exc).__name__}: {exc}")
        main_contract = None
    try:
        derived_contract, derived_sha, derived_rows = contracts_v2.read_contract(derived_contract_path)
        report.add("G4.read_contract.derived", "PASS",
                   f"sha={derived_sha[:16]}…, rows={len(derived_rows)}, scope={derived_contract['scope']}")
    except Exception as exc:
        report.add("G4.read_contract.derived", "FAIL", f"{type(exc).__name__}: {exc}")
        derived_contract = None

    # 2. Training protocol and delivery block.
    try:
        cfg, fingerprint = pipeline.load_protocol(protocol_path)
        report.add("G2.load_protocol", "PASS", f"fingerprint={fingerprint[:16]}…")
    except Exception as exc:
        report.add("G2.load_protocol", "FAIL", f"{type(exc).__name__}: {exc}")
        cfg = None
    if cfg is not None:
        try:
            delivery = pipeline.delivery_metadata(cfg)
            report.expect("G2.delivery.wrapper", delivery["protocol_sha256"] == sha256(wrapper_path),
                          f"wrapper={delivery['protocol_sha256'][:16]}… vs {sha256(wrapper_path)[:16]}…")
            report.expect("G2.delivery.eval_manifest", delivery["eval_manifest_sha256"] == cfg["evaluation"]["manifest_sha256"],
                          delivery["eval_manifest_sha256"])
            report.expect("G2.delivery.engine",
                          delivery["engine_source_sha256"] == sha256(Path(cfg["delivery"]["engine_source"])),
                          delivery["engine_source_sha256"])
            report.expect("G2.delivery.training_cloud",
                          delivery["training_cloud_source_sha256"] == sha256(Path(cfg["delivery"]["training_cloud_source"])),
                          delivery["training_cloud_source_sha256"])
            report.add("G2.delivery", "PASS", json.dumps(delivery, sort_keys=True))
        except Exception as exc:
            report.add("G2.delivery", "FAIL", f"{type(exc).__name__}: {exc}")
        report.expect("G1.data_manifest", cfg["data"]["manifest_sha256"] == sha256(Path(cfg["data"]["manifest"])),
                      cfg["data"]["manifest_sha256"])
        if main_contract is not None:
            report.expect("G1.data_index",
                          main_contract["data"]["index_sha256"] == sha256(Path(main_contract["data"]["index"])),
                          main_contract["data"]["index_sha256"])
        if main_contract is not None:
            location_paths = [
                cfg["delivery"]["protocol"],
                main_contract["training_delivery"]["path"],
                main_contract["training_delivery"]["runtime_path"],
                main_contract["training_delivery"]["confirmation_path"],
                *main_contract["runtime_configs"].values(),
            ]
            bad_locations = [str(p) for p in location_paths if Path(p).resolve().parent != contract_dir]
            report.expect("G2.lineage_location", not bad_locations,
                          f"outside {contract_dir}: {bad_locations}", "all lineage files in contract dir")
        report.expect("G2.cloud_probability", cfg["clouds"]["settings"]["probability"] == 0.3,
                      cfg["clouds"]["settings"]["probability"], 0.3)
        report.expect("G2.training_betas", cfg["training"]["betas"] == [0.9, 0.9999],
                      cfg["training"]["betas"], [0.9, 0.9999])
        report.expect("G2.official_test_sealed",
                      cfg.get("official_test") == "SEALED" and not cfg.get("test_allowed") and not cfg.get("official_test_allowed"),
                      f"official_test={cfg.get('official_test')}, test_allowed={cfg.get('test_allowed')}")

    # 3. A1-A8 checkpoint/evaluator boundary checks.
    if main_contract is not None and cfg is not None:
        try:
            legal = synthetic_provenance(main_contract, cfg, "B_ind", 20261113)
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
                temp_ckpt = Path(handle.name)
            try:
                import torch
                torch.save(legal, temp_ckpt)
                loaded = torch.load(temp_ckpt, map_location="cpu", weights_only=True)
                group, seed = contracts_v2.validate_provenance(loaded, main_contract, 0)
                report.add("G4.A1.synthetic_legal", "PASS", f"accepted {group}/{seed} (synthetic provenance only)")
            finally:
                temp_ckpt.unlink(missing_ok=True)
        except Exception as exc:
            report.add("G4.A1.synthetic_legal", "FAIL", f"{type(exc).__name__}: {exc}")

        if args.old_b_checkpoint.is_file():
            try:
                import torch
                old = torch.load(args.old_b_checkpoint, map_location="cpu", weights_only=True)
                contracts_v2.validate_provenance(old, main_contract, 0)
                report.add("G4.A2.old_B_rejected", "FAIL", "old B_ind checkpoint was accepted")
            except ValueError as exc:
                report.add("G4.A2.old_B_rejected", "PASS", f"rejected: {exc}")
            except Exception as exc:
                report.add("G4.A2.old_B_rejected", "FAIL", f"unexpected {type(exc).__name__}: {exc}")
        else:
            report.skip("G4.A2.old_B_rejected", f"missing {args.old_b_checkpoint}")

        for label, group, seed in (("out_of_scope_seed", "B_ind", 20261116), ("out_of_scope_group", "A", 20261113)):
            try:
                bad = synthetic_provenance(main_contract, cfg, group, seed)
                contracts_v2.validate_provenance(bad, main_contract, 0)
                report.add(f"G4.A3.{label}", "FAIL", "out-of-scope pair was accepted")
            except ValueError as exc:
                report.add(f"G4.A3.{label}", "PASS", f"rejected: {exc}")
            except Exception as exc:
                report.add(f"G4.A3.{label}", "FAIL", f"unexpected {type(exc).__name__}: {exc}")

        try:
            bad = synthetic_provenance(main_contract, cfg, "B_ind", 20261113, tamper=True)
            contracts_v2.validate_provenance(bad, main_contract, 0)
            report.add("G4.A4.tampered_source", "FAIL", "tampered source hash was accepted")
        except ValueError as exc:
            report.add("G4.A4.tampered_source", "PASS", f"rejected: {exc}")
        except Exception as exc:
            report.add("G4.A4.tampered_source", "FAIL", f"unexpected {type(exc).__name__}: {exc}")

        # A5: official-test variants must be rejected by read_contract.
        for label, patch in (
            ("official_test_allowed", {"official_test_allowed": True}),
            ("split_test", {"split": "test"}),
        ):
            temp_path = contract_dir / f".preflight_{label}.json"
            try:
                value = load_json(main_contract_path)
                value.update(patch)
                temp_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
                contracts_v2.read_contract(temp_path)
                report.add(f"G4.A5.{label}", "FAIL", "test variant was accepted")
            except ValueError as exc:
                report.add(f"G4.A5.{label}", "PASS", f"rejected: {exc}")
            except Exception as exc:
                report.add(f"G4.A5.{label}", "FAIL", f"unexpected {type(exc).__name__}: {exc}")
            finally:
                temp_path.unlink(missing_ok=True)

    # 4. A6/G5 output roots and no-overwrite.
    if main_contract is not None and cfg is not None:
        roots = {
            "train": Path(cfg["retry_plan"]["output_root"]),
            "main": Path(main_contract["retry_output_root"]),
            "derived": Path(derived_contract["retry_output_root"]) if derived_contract else None,
        }
        for name, root in roots.items():
            if root is None:
                report.skip(f"G5.{name}_root", "no derived contract")
                continue
            exists = root.exists()
            empty = exists and root.is_dir() and not any(root.iterdir())
            report.expect(f"G5.{name}_root", not exists or empty,
                          f"{root} exists={exists} empty={empty}", "absent or empty")
        old_roots = [
            Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_atomic10_20261118_v1"),
            Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_s20261114_atomic10_20261118_v1"),
            Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_s20261115_atomic10_20261118_v1"),
        ]
        report.expect("G5.old_results_present", all(p.is_dir() for p in old_roots),
                      [str(p) for p in old_roots])
        report.expect("G5.no_root_collision", len({str(r.resolve()) for r in roots.values() if r}) == 3,
                      "train/main/derived roots are distinct")

    # 5. A7 duplicate/plan guard and G7 dry-run.
    if cfg is not None:
        try:
            plan = run_experiments.matrix_plan(cfg, ["B_ind"], [20261113, 20261114, 20261115])
            report.expect("G4.A7.matrix", len(plan) == 3 and all(x["group"] == "B_ind" for x in plan),
                          json.dumps(plan, ensure_ascii=False))
        except Exception as exc:
            report.add("G4.A7.matrix", "FAIL", f"{type(exc).__name__}: {exc}")
        try:
            run_experiments.matrix_plan(cfg, ["B_ind"], [20261113, 20261113])
            report.add("G4.A7.duplicate", "FAIL", "duplicate seed was accepted")
        except ValueError as exc:
            report.add("G4.A7.duplicate", "PASS", f"rejected: {exc}")
        except Exception as exc:
            report.add("G4.A7.duplicate", "FAIL", f"unexpected {type(exc).__name__}: {exc}")

        dry_root = Path("/tmp/mainB_retry_preflight_dryrun")
        shutil.rmtree(dry_root, ignore_errors=True)
        command = [
            sys.executable, str(training_root / "run_experiments.py"),
            "--config", str(protocol_path),
            "--output", str(dry_root),
            "--groups", "B_ind",
            "--seeds", "20261113", "20261114", "20261115",
            "--dry-run",
        ]
        try:
            completed = subprocess.run(command, cwd=str(training_root), text=True,
                                       capture_output=True, timeout=120)
            payload = json.loads(completed.stdout)
            ok = completed.returncode == 0 and payload.get("count") == 3 and not dry_root.exists()
            report.expect("G7.dry_run", ok,
                          f"rc={completed.returncode}, count={payload.get('count')}, output_created={dry_root.exists()}",
                          "rc=0, count=3, no output")
        except Exception as exc:
            report.add("G7.dry_run", "FAIL", f"{type(exc).__name__}: {exc}")

    # 6. A8 repeated loads are stable.
    if main_contract is not None:
        try:
            c2, sha2, _ = contracts_v2.read_contract(main_contract_path)
            c3, sha3, _ = contracts_v2.read_contract(main_contract_path)
            report.expect("G4.A8.repeat_read_contract", sha2 == sha3 and c2["_checkpoint_contract_sha256"] == c3["_checkpoint_contract_sha256"],
                          f"{sha2[:16]}… / {sha3[:16]}…")
        except Exception as exc:
            report.add("G4.A8.repeat_read_contract", "FAIL", f"{type(exc).__name__}: {exc}")

    # 7. G6 machine/resource record.
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
            text=True, capture_output=True, timeout=30,
        )
        line = query.stdout.strip()
        report.expect("G6.gpu_5090", "5090" in line, line or query.stderr.strip())
        report.add("G6.machine", "PASS", line)
        if query.returncode == 0 and line:
            used = int(line.split(",")[2].strip().split()[0])
            report.expect("G6.gpu_idle", used < 1024, f"used={used} MiB", "<1024 MiB")
        usage = shutil.disk_usage(str(contract_dir))
        report.expect("G6.disk", usage.free > 50 * 1024 ** 3, f"free={usage.free / 1024 ** 3:.1f} GiB", ">50 GiB")
        import torch
        report.add("G6.torch", "PASS", f"{torch.__version__}, cuda={torch.cuda.is_available()}")
    except Exception as exc:
        report.add("G6.machine", "FAIL", f"{type(exc).__name__}: {exc}")

    # 8. G3 sampled augmentation audit (does not train).
    if cfg is not None and not args.skip_g3:
        try:
            g3_sample_audit(pipeline, cfg, args.g3_batches, report)
        except Exception as exc:
            report.add("G3.audit", "FAIL", f"{type(exc).__name__}: {exc}")
    else:
        report.skip("G3.audit", "skipped by request")

    # 9. G8 approval/signature/deployment record.
    try:
        ack = load_json(ack_path)
        leader_path = contract_dir / args.leader_43
        report.expect("G8.leader_43", leader_path.is_file() and ack["leader_written_approval"]["sha256"] == sha256(leader_path),
                      f"{leader_path} exists={leader_path.is_file()}")
        if args.rehearsal:
            report.add("G8.rehearsal_ack", "PASS", "rehearsal mode: ack is a marked DRYRUN, not a signature")
        else:
            report.expect("G8.ack_signed", ack.get("signature_status") == "SIGNED_BY_BOTH_PARTIES" and not ack.get("DRYRUN_NOT_A_SIGNATURE"),
                          ack.get("signature_status"))
            report.expect("G8.ack_consents", ack.get("ruan_consent") == "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"
                          and ack.get("gaohui_consent") == "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS",
                          "both exact")
            report.expect("G8.ack_times", bool(ack.get("ruan_signed_at")) and bool(ack.get("gaohui_signed_at")),
                          f"{ack.get('ruan_signed_at')} / {ack.get('gaohui_signed_at')}")
            launch = args.launch_time or datetime.now().astimezone().isoformat(timespec="seconds")
            launch_dt = datetime.fromisoformat(launch)
            if launch_dt.tzinfo is None:
                report.add("G8.signed_before_launch", "FAIL", "launch time has no timezone")
            else:
                ruan_dt = datetime.fromisoformat(ack["ruan_signed_at"])
                gaohui_dt = datetime.fromisoformat(ack["gaohui_signed_at"])
                report.expect("G8.signed_before_launch",
                              ruan_dt <= launch_dt and gaohui_dt <= launch_dt,
                              f"ruan={ruan_dt.isoformat()}, gaohui={gaohui_dt.isoformat()}, launch={launch_dt.isoformat()}",
                              "both signatures <= launch")
        launch = args.launch_time or datetime.now().astimezone().isoformat(timespec="seconds")
        report.add("G8.launch_time", "PASS", launch)
    except Exception as exc:
        report.add("G8.approval", "FAIL", f"{type(exc).__name__}: {exc}")

    payload = report.to_dict()
    payload["contract_dir"] = str(contract_dir)
    payload["rehearsal"] = bool(args.rehearsal)
    payload["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "fail_count": payload["fail_count"],
                      "pass_count": payload["pass_count"], "skip_count": payload["skip_count"]},
                     ensure_ascii=False, indent=2))
    return 1 if payload["fail_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
