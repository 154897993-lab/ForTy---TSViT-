#!/usr/bin/env python3
"""CAC production preflight: read_contract + A1-A8 + G1-G10.

Run on the server after deployment.  Read-only for training data and weights;
writes only the report and the preflight evidence directory inside the contract
directory.  Exits non-zero on any FAIL.  Leader release is recorded as PENDING,
not PASS: it is a separate written act after this preflight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

DEFAULT_CONTRACT_DIR = Path("/root/autodl-tmp/paper1_forty_unet/contracts/cac_20261120_v1")
DEFAULT_TRAINING_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")
OLD_B50 = Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_atomic10_20261118_v1/B_ind_seed20261113/best.pt")
OLD_B30 = Path("/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train/B_ind_seed20261113/best.pt")
PROBE = "pre3000_protocol_cac_20261120_PROBE.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, check_id, status, detail, expected=None):
        self.checks.append({"id": check_id, "status": status, "detail": detail, "expected": expected})
        print(f"[{status:7}] {check_id}: {detail}")

    def expect(self, check_id, condition, detail, expected=None):
        self.add(check_id, "PASS" if condition else "FAIL", detail, expected)

    def skip(self, check_id, detail):
        self.add(check_id, "SKIP", detail)

    def pending(self, check_id, detail):
        self.add(check_id, "PENDING", detail)

    def counts(self):
        return {
            "fail_count": sum(c["status"] == "FAIL" for c in self.checks),
            "pass_count": sum(c["status"] == "PASS" for c in self.checks),
            "skip_count": sum(c["status"] == "SKIP" for c in self.checks),
            "pending_count": sum(c["status"] == "PENDING" for c in self.checks),
        }


def import_stack(contract_dir: Path, training_root: Path):
    sys.path.insert(0, str(training_root))
    sys.path.insert(0, str(contract_dir / "code"))
    import contracts_v2
    import pipeline
    import run_experiments
    return contracts_v2, pipeline, run_experiments


def synthetic_cac(contract: dict, protocol: dict, seed: int = 20261113, *, group="CAC",
                  variant="additive", tamper=False) -> dict:
    names = ("train.py", "fit_train32.py", "evaluate.py", "check_data.py", "run_experiments.py",
             "summarize_runs.py", "pipeline.py", "data.py", "record_io.py", "model.py",
             "forest_unet.py", "forty_adapter.py", "metrics_reference.py",
             "ruan_cloud_provider.py", "ruan_cloud_provider_v1_2.py", "g_erase.py", "cac.py")
    sources = {name: contract["training_sources"][name] for name in names}
    if tamper:
        sources["cac.py"] = "0" * 64
    return {
        "format_version": 2,
        "model_version": "unet_v0.1",
        "model_config": {"in_channels": 40, "num_classes": 8, "base_channels": 16, "use_edge": False},
        "state_dict": {},
        "epoch": 100,
        "group": group,
        "seed": seed,
        "provenance": {
            "native_group": group,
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
            "cloud_mode": "cac",
            "training_variant": variant,
            "cloud_probability": protocol["clouds"]["settings"]["probability"],
            "cac_alpha": 1.0,
            "cac_lambda": 1.0,
            "cac_temperature": 1.0,
        },
    }


def g9_unit(contract_dir: Path, report: Report) -> None:
    try:
        import torch
        import cac
        torch.manual_seed(7)
        clean, cloud = torch.randn(2, 8, 5, 5), torch.randn(2, 8, 5, 5)
        impl = float(cac.per_pixel_kl(clean, cloud).mean())
        p = torch.softmax(clean, 1).numpy()
        q = torch.log_softmax(cloud, 1).numpy()
        import numpy as np
        hand = float((p * (np.log(np.maximum(p, 1e-30)) - q)).sum(1).mean())
        report.expect("G9.hand_kl", abs(impl - hand) < 1e-6, f"{impl:.10f} vs {hand:.10f}", "<1e-6")

        clean_g = torch.randn(1, 8, 4, 4, requires_grad=True)
        cloud_g = torch.randn(1, 8, 4, 4, requires_grad=True)
        kl = cac.per_pixel_kl(clean_g, cloud_g).mean()
        gc, gq = torch.autograd.grad(kl, [clean_g, cloud_g], allow_unused=True)
        report.expect("G9.kl_gradient_isolation",
                      (gc is None or torch.count_nonzero(gc) == 0) and gq is not None
                      and torch.count_nonzero(gq) > 0,
                      f"clean={'None' if gc is None else int(torch.count_nonzero(gc))}, "
                      f"cloud_nonzero={None if gq is None else int(torch.count_nonzero(gq))}")

        target = torch.randint(0, 8, (1, 6, 6))
        target[0, 0, 0] = -1
        valid = target != -1
        c1, q1 = torch.randn(1, 8, 6, 6), torch.randn(1, 8, 6, 6)
        got = float(cac.masked_mean(cac.per_pixel_kl(c1, q1), valid))
        p1 = torch.softmax(c1, 1).numpy()
        q1n = torch.log_softmax(q1, 1).numpy()
        ref = float((p1 * (np.log(np.maximum(p1, 1e-30)) - q1n)).sum(1)[valid.numpy()].mean())
        report.expect("G9.mask_exclusion", abs(got - ref) < 1e-6, f"{got:.10f} vs {ref:.10f}", "<1e-6")

        try:
            cac.cac_losses(torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4),
                           torch.full((1, 4, 4), -1))
            report.add("G9.all_ignore_refused", "FAIL", "returned a value")
        except ValueError as exc:
            report.add("G9.all_ignore_refused", "PASS", str(exc))
    except Exception as exc:  # noqa: BLE001
        report.add("G9.unit", "FAIL", f"{type(exc).__name__}: {exc}")


def run_probe(script: Path, args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], cwd=str(cwd), text=True,
                          capture_output=True, timeout=900)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-dir", type=Path, default=DEFAULT_CONTRACT_DIR)
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--protocol", default="pre3000_protocol_cac_20261120.json")
    parser.add_argument("--wrapper", default="P2_eval_wrapper_cac_20261120.json")
    parser.add_argument("--ack", default="joint_ack_SIGNED.json")
    parser.add_argument("--main-contract", default="P2_eval_contract_cac_20261120_v1.json")
    parser.add_argument("--derived-contract", default="P2_derived_contract_cac_20261120_v1.json")
    parser.add_argument("--g3-batches", type=int, default=20)
    parser.add_argument("--skip-true-path", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    report = Report()
    contract_dir = args.contract_dir.resolve()
    training_root = args.training_root.resolve()
    report_path = args.report or contract_dir / "preflight_report.json"
    evidence_dir = contract_dir / "preflight_evidence"
    evidence_dir.mkdir(exist_ok=True)

    contracts_v2, pipeline, run_experiments = import_stack(contract_dir, training_root)
    main_path = contract_dir / args.main_contract
    derived_path = contract_dir / args.derived_contract
    protocol_path = contract_dir / args.protocol
    wrapper_path = contract_dir / args.wrapper
    ack_path = contract_dir / args.ack

    # G4 read_contract
    try:
        main_contract, main_sha, main_rows = contracts_v2.read_contract(main_path)
        report.add("G4.read_contract.main", "PASS", f"sha={main_sha[:16]}… rows={len(main_rows)} scope={main_contract['scope']}")
    except Exception as exc:  # noqa: BLE001
        report.add("G4.read_contract.main", "FAIL", f"{type(exc).__name__}: {exc}")
        main_contract = None
    try:
        derived_contract, derived_sha, derived_rows = contracts_v2.read_contract(derived_path)
        report.add("G4.read_contract.derived", "PASS", f"sha={derived_sha[:16]}… rows={len(derived_rows)} scope={derived_contract['scope']}")
    except Exception as exc:  # noqa: BLE001
        report.add("G4.read_contract.derived", "FAIL", f"{type(exc).__name__}: {exc}")
        derived_contract = None

    # G2 protocol/delivery
    try:
        cfg, fingerprint = pipeline.load_protocol(protocol_path)
        report.add("G2.load_protocol", "PASS", f"fingerprint={fingerprint[:16]}…")
    except Exception as exc:  # noqa: BLE001
        report.add("G2.load_protocol", "FAIL", f"{type(exc).__name__}: {exc}")
        cfg = None

    if cfg is not None:
        try:
            delivery = pipeline.delivery_metadata(cfg)
            report.expect("G2.delivery.wrapper", delivery["protocol_sha256"] == sha256(wrapper_path),
                          f"{delivery['protocol_sha256'][:16]}… vs {sha256(wrapper_path)[:16]}…")
            report.expect("G2.delivery.eval_manifest",
                          delivery["eval_manifest_sha256"] == cfg["evaluation"]["manifest_sha256"],
                          delivery["eval_manifest_sha256"])
            report.expect("G2.delivery.engine",
                          delivery["engine_source_sha256"] == sha256(Path(cfg["delivery"]["engine_source"])),
                          delivery["engine_source_sha256"])
            report.expect("G2.delivery.training_cloud",
                          delivery["training_cloud_source_sha256"] == sha256(Path(cfg["delivery"]["training_cloud_source"])),
                          delivery["training_cloud_source_sha256"])
        except Exception as exc:  # noqa: BLE001
            report.add("G2.delivery", "FAIL", f"{type(exc).__name__}: {exc}")

        report.expect("G1.data_manifest", cfg["data"]["manifest_sha256"] == sha256(Path(cfg["data"]["manifest"])),
                      cfg["data"]["manifest_sha256"])
        if main_contract is not None:
            report.expect("G1.data_index",
                          main_contract["data"]["index_sha256"] == sha256(Path(main_contract["data"]["index"])),
                          main_contract["data"]["index_sha256"])
            location_paths = [cfg["delivery"]["protocol"], main_contract["training_delivery"]["path"],
                              main_contract["training_delivery"]["runtime_path"],
                              main_contract["training_delivery"]["confirmation_path"],
                              *main_contract["runtime_configs"].values()]
            bad = [str(p) for p in location_paths if Path(p).resolve().parent != contract_dir]
            report.expect("G2.lineage_location", not bad, f"outside: {bad}", "all in contract dir")
            report.expect("G2.runtime_configs.all_cac",
                          all(Path(p).name == args.protocol for p in main_contract["runtime_configs"].values()),
                          str(main_contract["runtime_configs"]))
        report.expect("G2.cloud_probability", float(cfg["clouds"]["settings"]["probability"]) == 1.0,
                      cfg["clouds"]["settings"]["probability"], 1.0)
        spec = cfg.get("cac", {})
        report.expect("G2.cac_values",
                      (spec.get("alpha"), spec.get("lambda"), spec.get("temperature")) == (1.0, 1.0, 1.0),
                      f"alpha={spec.get('alpha')} lambda={spec.get('lambda')} T={spec.get('temperature')}")
        report.expect("G2.cac_mask",
                      spec.get("kl_mask") == "valid_label_mask_shared_with_both_segmentation_terms"
                      and spec.get("all_ignore_policy") == "audit_only_skip_backward_optimizer_bn",
                      f"{spec.get('kl_mask')} / {spec.get('all_ignore_policy')}")
        report.expect("G2.cac_forward_order", spec.get("forward_order") == ["clean", "cloud"],
                      str(spec.get("forward_order")))
        report.expect("G2.cac_value_status",
                      spec.get("value_status") == "LOCKED_BY_SIGN_PRE_MAGNITUDE_CHECK",
                      str(spec.get("value_status")))
        report.expect("G2.training_betas", cfg["training"]["betas"] == [0.9, 0.9999], cfg["training"]["betas"])
        report.expect("G2.official_test_sealed",
                      cfg.get("official_test") == "SEALED" and not cfg.get("test_allowed")
                      and not cfg.get("official_test_allowed"), cfg.get("official_test"))
        report.expect("G2.cac_source_present", cfg["training_source_hashes"].get("cac.py") == sha256(training_root / "cac.py"),
                      cfg["training_source_hashes"].get("cac.py"))

    # A1-A8
    if main_contract is not None and cfg is not None:
        try:
            import torch
            legal = synthetic_cac(main_contract, cfg)
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
                temp = Path(handle.name)
            try:
                torch.save(legal, temp)
                loaded = torch.load(temp, map_location="cpu", weights_only=True)
                group, seed = contracts_v2.validate_provenance(loaded, main_contract, main_sha)
                report.add("G4.A1.synthetic_legal", "PASS", f"accepted {group}/{seed}")
            finally:
                temp.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            report.add("G4.A1.synthetic_legal", "FAIL", f"{type(exc).__name__}: {exc}")

        for label, old_path in (("old_B50", OLD_B50), ("old_B30", OLD_B30)):
            if old_path.is_file():
                try:
                    import torch
                    old = torch.load(old_path, map_location="cpu", weights_only=True)
                    contracts_v2.validate_provenance(old, main_contract, main_sha)
                    report.add(f"G4.A2.{label}_rejected", "FAIL", "accepted unexpectedly")
                except Exception as exc:  # noqa: BLE001
                    report.add(f"G4.A2.{label}_rejected", "PASS", f"rejected: {exc}")
            else:
                report.skip(f"G4.A2.{label}_rejected", f"missing {old_path}")

        for label, group, seed in (("out_of_scope_seed", "CAC", 20261116),
                                   ("out_of_scope_group", "B_ind", 20261113)):
            try:
                contracts_v2.validate_provenance(synthetic_cac(main_contract, cfg, seed, group=group),
                                                 main_contract, main_sha)
                report.add(f"G4.A3.{label}", "FAIL", "accepted unexpectedly")
            except Exception as exc:  # noqa: BLE001
                report.add(f"G4.A3.{label}", "PASS", f"rejected: {exc}")

        try:
            contracts_v2.validate_provenance(synthetic_cac(main_contract, cfg, tamper=True),
                                             main_contract, main_sha)
            report.add("G4.A4.tampered_source", "FAIL", "accepted unexpectedly")
        except Exception as exc:  # noqa: BLE001
            report.add("G4.A4.tampered_source", "PASS", f"rejected: {exc}")

        for label, patch in (("official_test_allowed", {"official_test_allowed": True}),
                             ("split_test", {"split": "test"})):
            temp_path = contract_dir / f".preflight_{label}.json"
            try:
                value = load_json(main_path)
                value.update(patch)
                temp_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
                contracts_v2.read_contract(temp_path)
                report.add(f"G4.A5.{label}", "FAIL", "accepted unexpectedly")
            except Exception as exc:  # noqa: BLE001
                report.add(f"G4.A5.{label}", "PASS", f"rejected: {exc}")
            finally:
                temp_path.unlink(missing_ok=True)

        try:
            c2, s2, _ = contracts_v2.read_contract(main_path)
            c3, s3, _ = contracts_v2.read_contract(main_path)
            report.expect("G4.A8.repeat_read", s2 == s3 and
                          c2["_checkpoint_contract_sha256"] == c3["_checkpoint_contract_sha256"],
                          f"{s2[:16]}… / {s3[:16]}…")
        except Exception as exc:  # noqa: BLE001
            report.add("G4.A8.repeat_read", "FAIL", f"{type(exc).__name__}: {exc}")

    # G5 roots
    if main_contract is not None and cfg is not None and derived_contract is not None:
        roots = {"train": Path(cfg["cac_plan"]["output_root"]),
                 "main": Path(main_contract["retry_output_root"]),
                 "derived": Path(derived_contract["retry_output_root"])}
        for name, root in roots.items():
            exists = root.exists()
            empty = exists and root.is_dir() and not any(root.iterdir())
            report.expect(f"G5.{name}_root", not exists or empty, f"{root} exists={exists} empty={empty}", "absent/empty")
        report.expect("G5.no_root_collision", len({str(r.resolve()) for r in roots.values()}) == 3,
                      "train/main/derived distinct")
    old_roots = [Path("/root/autodl-tmp/paper1_forty_unet/results/P2_core_atomic10_20261118_v1"),
                 Path("/root/autodl-tmp/paper1_forty_unet/results/mainB_retry_20261119_v1/train")]
    report.expect("G5.old_results_present", all(p.is_dir() for p in old_roots), [str(p) for p in old_roots])

    # A7 matrix / G7 dry-run
    if cfg is not None:
        try:
            plan = run_experiments.matrix_plan(cfg, ["CAC"], [20261113, 20261114, 20261115])
            report.expect("G4.A7.matrix", len(plan) == 3 and all(x["group"] == "CAC" for x in plan),
                          json.dumps(plan, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            report.add("G4.A7.matrix", "FAIL", f"{type(exc).__name__}: {exc}")
        try:
            run_experiments.matrix_plan(cfg, ["CAC"], [20261113, 20261113])
            report.add("G4.A7.duplicate", "FAIL", "accepted unexpectedly")
        except Exception as exc:  # noqa: BLE001
            report.add("G4.A7.duplicate", "PASS", f"rejected: {exc}")

        dry_root = Path("/tmp/cac_preflight_dryrun")
        shutil.rmtree(dry_root, ignore_errors=True)
        completed = subprocess.run([sys.executable, str(training_root / "run_experiments.py"),
                                    "--config", str(protocol_path), "--output", str(dry_root),
                                    "--groups", "CAC", "--seeds", "20261113", "20261114", "20261115",
                                    "--dry-run"], cwd=str(training_root), text=True, capture_output=True,
                                   timeout=120)
        try:
            payload = json.loads(completed.stdout)
            ok = completed.returncode == 0 and payload.get("count") == 3 and not dry_root.exists()
            report.expect("G7.dry_run", ok,
                          f"rc={completed.returncode} count={payload.get('count')} output_created={dry_root.exists()}",
                          "rc=0 count=3 no output")
        except Exception as exc:  # noqa: BLE001
            report.add("G7.dry_run", "FAIL", f"{type(exc).__name__}: {exc} {completed.stderr[:200]}")

    # G3 cloud audit: probability 1.0 means every sample gets a cloud view
    if cfg is not None:
        try:
            import itertools
            clouds = pipeline.Clouds(cfg, required=True)
            dataset = pipeline.make_data(cfg, "train")
            batches = pipeline.loader(dataset, cfg, training=True, seed=cfg["training_seeds"][0])
            total = applied = 0
            season_counts, coverages = [], []
            for batch in itertools.islice(batches, args.g3_batches):
                _, mask, metadata = clouds.apply(batch["s2"], batch["id"], "cac", "training",
                                                 cfg["training_seeds"][0], 1)
                for seasons, flag in zip(metadata["seasons_per_sample"], metadata["applied"]):
                    total += 1
                    if flag:
                        applied += 1
                        season_counts.append(len(seasons))
                for value in metadata.get("coverage_per_sample_season", []):
                    coverages.extend(value if isinstance(value, (list, tuple)) else [value])
            fraction = applied / total if total else 0.0
            report.expect("G3.applied_fraction", total > 0 and applied == total,
                          f"{applied}/{total} = {fraction:.4f}", "1.0 (probability=1.0)")
            report.expect("G3.seasons", all(2 <= n <= 4 for n in season_counts),
                          f"min={min(season_counts) if season_counts else None} max={max(season_counts) if season_counts else None}")
            if coverages:
                report.add("G3.coverage_range", "PASS", f"min={min(coverages):.4f} max={max(coverages):.4f}")
            report.add("G3.sample_size", "PASS", f"{total} samples from {args.g3_batches} batches")
        except Exception as exc:  # noqa: BLE001
            report.add("G3.audit", "FAIL", f"{type(exc).__name__}: {exc}")

    # G9 live unit checks
    g9_unit(contract_dir, report)

    # G10 contract/weight identity on production contracts
    try:
        probe_script = contract_dir / "g10_contract_probe.py"
        completed = subprocess.run([sys.executable, str(probe_script), "--contract-dir", str(contract_dir)],
                                   cwd=str(contract_dir), text=True, capture_output=True, timeout=300)
        result = load_json(contract_dir / "g10_contract_probe.json")
        report.expect("G10.contract_identity", completed.returncode == 0 and result.get("status") == "PASS",
                      f"rc={completed.returncode} fail={result.get('fail_count')} checks={len(result.get('checks', []))}")
    except Exception as exc:  # noqa: BLE001
        report.add("G10.contract_identity", "FAIL", f"{type(exc).__name__}: {exc}")

    # G9/G10 true-path at the deployed entry
    if not args.skip_true_path:
        out_dir = evidence_dir / "g9_true_path"
        shutil.rmtree(out_dir, ignore_errors=True)
        try:
            completed = run_probe(contract_dir / "g9_true_path.py",
                                  ["--config", str(contract_dir / PROBE), "--out", str(out_dir),
                                   "--seed", "20261113", "--device", "cuda"], training_root)
            result = load_json(out_dir / "g9_true_path.json")
            ok = completed.returncode == 0 and result.get("status") == "PASS"
            report.expect("G9.true_path", ok,
                          f"rc={completed.returncode} pairs={result.get('pairs_ok')} "
                          f"order={result.get('order_clean_then_cloud_ok')} forwards={result.get('training_forward_count')} "
                          f"val_clean_only={result.get('validation_clean_only')}")
            audit = result.get("first_pair_audit") or {}
            report.expect("G10.pair_audit",
                          audit.get("pair_ok") is True and audit.get("applied_count") == audit.get("batch_size"),
                          f"{audit.get('applied_count')}/{audit.get('batch_size')} applied, ids={len(audit.get('ids', []))}")
        except Exception as exc:  # noqa: BLE001
            report.add("G9.true_path", "FAIL", f"{type(exc).__name__}: {exc}")
    else:
        report.skip("G9.true_path", "skipped by request")

    # G6 machine
    try:
        import torch
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                                "--format=csv,noheader"], text=True, capture_output=True, timeout=30)
        line = query.stdout.strip()
        report.expect("G6.gpu_5090", "5090" in line, line)
        used = int(line.split(",")[2].strip().split()[0]) if query.returncode == 0 and line else None
        report.expect("G6.gpu_idle", used is not None and used < 1024, f"used={used} MiB", "<1024 MiB")
        free = shutil.disk_usage(str(contract_dir)).free
        report.expect("G6.disk", free > 50 * 1024 ** 3, f"free={free / 1024 ** 3:.1f} GiB", ">50 GiB")
        report.add("G6.torch", "PASS", f"{torch.__version__} cuda={torch.cuda.is_available()}")
    except Exception as exc:  # noqa: BLE001
        report.add("G6.machine", "FAIL", f"{type(exc).__name__}: {exc}")

    # G8 signatures and release
    try:
        ack = load_json(ack_path)
        report.expect("G8.ack_signed", ack.get("signature_status") == "SIGNED_BY_BOTH_PARTIES",
                      ack.get("signature_status"))
        report.expect("G8.ack_consents",
                      ack.get("ruan_consent") == "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS"
                      and ack.get("gaohui_consent") == "CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS",
                      "both exact")
        docs = {item["role"]: item["sha256"] for item in ack.get("documents", [])}
        report.expect("G8.ack_binds_pw", docs.get("protocol") == sha256(protocol_path)
                      and docs.get("wrapper") == sha256(wrapper_path), str(list(docs)))
        report.expect("G8.times", bool(ack.get("ruan_signed_at")) and bool(ack.get("gaohui_signed_at")),
                      f"{ack.get('ruan_signed_at')} / {ack.get('gaohui_signed_at')}")
        try:
            finalization = load_json(protocol_path).get("finalization", {})
            prepared = datetime.fromisoformat(finalization.get("prepared_at"))
            ruan = datetime.fromisoformat(ack["ruan_signed_at"])
            gaohui = datetime.fromisoformat(ack["gaohui_signed_at"])
            now = datetime.now().astimezone()
            ordered = prepared <= ruan <= now and prepared <= gaohui <= now
            report.expect("G8.sign_before_preflight", ordered,
                          f"prepared={prepared.isoformat()} ruan={ruan.isoformat()} "
                          f"gaohui={gaohui.isoformat()} preflight={now.isoformat(timespec='seconds')}",
                          "finalization <= signatures <= preflight")
        except Exception as exc:  # noqa: BLE001
            report.add("G8.sign_before_preflight", "FAIL", f"{type(exc).__name__}: {exc}")
        delegation = contract_dir / "14_阮侧代填授权记录_CAC_20261120.json"
        report.expect("G8.delegation_record", delegation.is_file() and
                      load_json(delegation).get("ack_sha256") == sha256(ack_path),
                      f"{delegation.name} exists={delegation.is_file()}")
        report.pending("G8.leader_release",
                       "PENDING: 组长独立复核后的书面放行是技术预检之后的独立行为；本报告不作放行证据")
        report.pending("G8.launch_receipt", "PENDING: 开跑回执须在组长放行后按实际时间生成")
    except Exception as exc:  # noqa: BLE001
        report.add("G8.record", "FAIL", f"{type(exc).__name__}: {exc}")

    counts = report.counts()
    payload = {
        "checks": report.checks,
        **counts,
        "contract_dir": str(contract_dir),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "official_test_accessed": False,
        "training_performed": False,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False))
    return 1 if counts["fail_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
