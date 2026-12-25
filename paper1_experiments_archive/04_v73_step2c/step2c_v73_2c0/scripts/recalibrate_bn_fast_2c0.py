"""Step 2C-0 fast multi-model BatchNorm recalibration (bit-exact single pass).

Loads all remaining uncalibrated checkpoints onto GPU at once (~23 MB each) and
runs ONE deterministic FP32 forward pass over train_20k.csv (20,000 tiles,
batch_size=32, 625 batches, mode=clean, augment_geom=False, no cloud), instead
of re-decompressing the tar_npz dataset once per checkpoint.

Also includes one already-recalibrated checkpoint in the same pass as a live
bit-exact cross-check against the single-model pass.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
NORM_SHA256 = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
TRAIN_SHA256 = "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229"
BATCH_SIZE = 32
SAMPLES = 20000
BATCHES = 625
BN_LAYERS = 18

sys.path.insert(0, str(REPO))
from forty_adapter import flatten_s2  # noqa: E402
from v72_data import ForTyV72Dataset, NormStats, file_sha256  # noqa: E402
from v72_eval_common import load_checkpoint, require_frozen_cloud  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    header = f"{array.dtype}{list(array.shape)}".encode()
    return hashlib.sha256(header + array.tobytes(order="C")).hexdigest()


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def prepare_model(row: dict, norm: NormStats, device: torch.device) -> dict:
    source = Path(row["checkpoint"])
    if file_sha256(source) != row["sha256"]:
        raise RuntimeError(f"Checkpoint hash changed since manifest: {source}")
    model, checkpoint = load_checkpoint(source, norm.sha256, group=row["group"])
    if int(checkpoint["seed"]) != int(row["seed"]) or int(checkpoint["epoch"]) != int(row["epoch"]):
        raise RuntimeError(f"Checkpoint identity mismatch: {source}")
    model.to(device)
    bns = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)]
    if len(bns) != BN_LAYERS:
        raise RuntimeError(f"Found {len(bns)} BatchNorm2d modules, expected {BN_LAYERS}")
    backup = {name: (module.running_mean.detach().cpu().clone(),
                     module.running_var.detach().cpu().clone(),
                     int(module.num_batches_tracked.item())) for name, module in bns}
    momenta = {name: module.momentum for name, module in bns}
    if any(value != 0.1 for value in momenta.values()):
        raise RuntimeError(f"Unexpected original BN momentum: {sorted(set(momenta.values()))}")
    params_before = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}
    param_hashes = {name: tensor_sha256(param) for name, param in params_before.items()}

    model.eval()
    for _, module in bns:
        module.reset_running_stats()
        module.momentum = None
        module.train()

    return {
        "row": row, "source": source, "model": model, "checkpoint": checkpoint,
        "bns": bns, "backup": backup, "momenta": momenta,
        "params_before": params_before, "param_hashes": param_hashes,
    }


def finalize_and_save(entry: dict, count: int, elapsed: float, args, device: torch.device) -> dict:
    row = entry["row"]
    source = entry["source"]
    model = entry["model"]
    checkpoint = entry["checkpoint"]
    bns = entry["bns"]
    backup = entry["backup"]
    momenta = entry["momenta"]
    params_before = entry["params_before"]
    param_hashes = entry["param_hashes"]

    for name, module in bns:
        module.momentum = momenta[name]
    model.eval()

    if count != BATCHES:
        raise RuntimeError(f"{source}: {count} batches, expected {BATCHES}")

    bn_report = {}
    for name, module in bns:
        nbt = int(module.num_batches_tracked.item())
        if nbt != BATCHES:
            raise RuntimeError(f"{source}:{name} num_batches_tracked={nbt}, expected {BATCHES}")
        mean = module.running_mean.detach().cpu()
        var = module.running_var.detach().cpu()
        if not bool(torch.isfinite(mean).all() and torch.isfinite(var).all()):
            raise RuntimeError(f"{source}:{name} non-finite running statistics")
        if not bool((var > 0).all()):
            raise RuntimeError(f"{source}:{name} non-positive running variance")
        old_mean, old_var, _ = backup[name]
        mean_diff = float((mean - old_mean).abs().max())
        var_diff = float((var - old_var).abs().max())
        if mean_diff == 0.0 and var_diff == 0.0:
            raise RuntimeError(f"{source}:{name} running statistics were not updated")
        bn_report[name] = {
            "num_batches_tracked": nbt,
            "running_mean_sha256": tensor_sha256(mean),
            "running_var_sha256": tensor_sha256(var),
            "max_abs_mean_change": mean_diff,
            "max_abs_var_change": var_diff,
            "running_var_min": float(var.min()),
            "running_var_max": float(var.max()),
        }
    if any(module.momentum is None for _, module in bns):
        raise RuntimeError("BN momentum was not restored")
    if model.training:
        raise RuntimeError("Model must be in eval mode after recalibration")

    max_param_diff = 0.0
    for name, param in model.named_parameters():
        diff = float((param.detach().cpu() - params_before[name]).abs().max())
        max_param_diff = max(max_param_diff, diff)
        if diff != 0.0 or tensor_sha256(param) != param_hashes[name]:
            raise RuntimeError(f"{source}:{name} learnable parameter changed (max diff {diff})")

    state = {key: value.detach().to("cpu").clone() for key, value in model.state_dict().items()}
    if set(state) != set(checkpoint["state_dict"]):
        raise RuntimeError("state_dict key set changed")
    payload = dict(checkpoint)
    payload["state_dict"] = state
    payload["recalibration"] = {
        "protocol": "step2c0_bn_recalibration_v1",
        "source_checkpoint": str(source), "source_checkpoint_sha256": row["sha256"],
        "source_cloud_haze_v2_sha256": checkpoint["provenance"]["cloud_haze_v2_sha256"],
        "clean_manifest": str(INPUTS / "train_20k.csv"), "clean_manifest_sha256": TRAIN_SHA256,
        "clean_view": "mode=clean, augment_geom=False, deterministic order, no cloud",
        "samples": SAMPLES, "batch_size": BATCH_SIZE, "batches": count,
        "bn_modules": len(bns), "num_batches_tracked": BATCHES,
        "momentum_during_pass": None, "momentum_restored": 0.1,
        "precision": "float32", "device": str(device), "data_source": "live_dataset_batched",
        "max_abs_param_diff": max_param_diff, "params_bitwise_unchanged": True,
        "running_stats_sha256": {name: {"mean": info["running_mean_sha256"],
                                        "var": info["running_var_sha256"]}
                                 for name, info in bn_report.items()},
        "elapsed_seconds": elapsed, "created_utc": utc_now(),
    }
    out_dir = args.output / row["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"epoch_{int(row['epoch']):02d}.pt"
    tmp = target.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    target_sha = file_sha256(target)

    reloaded = torch.load(target, map_location="cpu", weights_only=True)
    for name, _ in bns:
        if not torch.equal(reloaded["state_dict"][f"{name}.running_mean"],
                           state[f"{name}.running_mean"]):
            raise RuntimeError(f"Reloaded running_mean mismatch for {name}")
        if not torch.equal(reloaded["state_dict"][f"{name}.running_var"],
                           state[f"{name}.running_var"]):
            raise RuntimeError(f"Reloaded running_var mismatch for {name}")
    if reloaded["recalibration"]["protocol"] != "step2c0_bn_recalibration_v1":
        raise RuntimeError("Reloaded recalibration provenance missing")

    record = {
        "run_id": row["run_id"], "group": row["group"], "seed": int(row["seed"]),
        "epoch": int(row["epoch"]), "source_checkpoint": str(source),
        "source_sha256": row["sha256"], "recalibrated_checkpoint": str(target),
        "recalibrated_sha256": target_sha, "bytes": target.stat().st_size,
        "samples": SAMPLES, "batches": count, "batch_size": BATCH_SIZE,
        "bn_modules": len(bns), "momenta_original": sorted(set(momenta.values())),
        "max_abs_param_diff": max_param_diff, "params_bitwise_unchanged": True,
        "data_source": "live_dataset_batched", "elapsed_seconds": elapsed,
        "bn": bn_report, "created_utc": utc_now(),
    }
    write_json(args.records / f"{row['run_id']}_epoch_{int(row['epoch']):02d}.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=WORK / "00_stage" / "weights_manifest_2c0.csv")
    parser.add_argument("--output", type=Path, default=WORK / "01_recal")
    parser.add_argument("--records", type=Path, default=WORK / "01_recal" / "records")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.records.mkdir(parents=True, exist_ok=True)

    frozen = require_frozen_cloud()
    norm = NormStats.from_json(INPUTS / "norm_stats.json", expected_sha256=NORM_SHA256)
    if file_sha256(INPUTS / "train_20k.csv") != TRAIN_SHA256:
        raise RuntimeError("train_20k.csv hash changed")

    rows = load_manifest(args.manifest)
    if len(rows) != 36:
        raise RuntimeError(f"Expected 36 rows in manifest, got {len(rows)}")

    done_records = {}
    todo_rows = []
    cross_check_row = None
    for row in rows:
        key = (row["run_id"], int(row["epoch"]))
        rec_path = args.records / f"{row['run_id']}_epoch_{int(row['epoch']):02d}.json"
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf8"))
            ckpt_path = Path(rec["recalibrated_checkpoint"])
            if ckpt_path.is_file() and file_sha256(ckpt_path) == rec["recalibrated_sha256"]:
                done_records[key] = rec
                if cross_check_row is None:
                    cross_check_row = row
                continue
        todo_rows.append(row)

    print(f"[recal-fast] already done: {len(done_records)}, remaining: {len(todo_rows)}", flush=True)
    device = torch.device(args.device)

    if todo_rows:
        entries = [prepare_model(row, norm, device) for row in todo_rows]
        xcheck_entry = prepare_model(cross_check_row, norm, device) if cross_check_row is not None else None
        all_entries = entries + ([xcheck_entry] if xcheck_entry is not None else [])
        print(f"[recal-fast] loaded {len(all_entries)} models onto {device} "
              f"(incl. {1 if xcheck_entry else 0} bit-exact cross-check)", flush=True)

        dataset = ForTyV72Dataset(
            INPUTS / "train_20k.csv", "train", norm, mode="clean", augment_geom=False,
            storage="tar_npz", scale_mode="reflectance", data_root=DATA_ROOT,
            allow_test=False, verify_sha256=False,
        )
        if len(dataset) != SAMPLES:
            raise RuntimeError(f"train_20k has {len(dataset)} rows, expected {SAMPLES}")
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            drop_last=False, prefetch_factor=4)

        started = time.perf_counter()
        count = 0
        try:
            with torch.inference_mode():
                for batch in loader:
                    optical = flatten_s2(batch["s2_clean"]).to(device, non_blocking=True)
                    for entry in all_entries:
                        logits = entry["model"](optical)
                        if not bool(torch.isfinite(logits).all()):
                            raise RuntimeError(f"Non-finite logits for {entry['row']['run_id']}")
                    count += 1
                    if count % 125 == 0:
                        el = time.perf_counter() - started
                        print(f"[recal-fast] batch {count}/{BATCHES} ({el:.1f}s)", flush=True)
        finally:
            dataset.close()
        elapsed = time.perf_counter() - started
        print(f"[recal-fast] single pass finished {count} batches in {elapsed:.1f}s", flush=True)

        if xcheck_entry is not None:
            key = (cross_check_row["run_id"], int(cross_check_row["epoch"]))
            ref_bn = done_records[key]["bn"]
            for name, module in xcheck_entry["bns"]:
                m_sha = tensor_sha256(module.running_mean)
                v_sha = tensor_sha256(module.running_var)
                if m_sha != ref_bn[name]["running_mean_sha256"] or v_sha != ref_bn[name]["running_var_sha256"]:
                    raise RuntimeError(f"Bit-exact cross-check FAILED on {name}!")
            print(f"[recal-fast] bit-exact cross-check PASSED on {key[0]} epoch {key[1]} (all 18 BN layers SHA-256 identical)", flush=True)

        for entry in entries:
            rec = finalize_and_save(entry, count, elapsed, args, device)
            key = (entry["row"]["run_id"], int(entry["row"]["epoch"]))
            done_records[key] = rec
            print(f"[recal-fast] saved {key[0]} epoch {key[1]} sha={rec['recalibrated_sha256'][:16]}...", flush=True)

    fields = ("run_id", "group", "seed", "epoch", "source_checkpoint", "source_sha256",
              "recalibrated_checkpoint", "recalibrated_sha256", "samples", "batches",
              "bn_modules", "max_abs_param_diff", "elapsed_seconds", "created_utc")
    log_rows = []
    for row in rows:
        key = (row["run_id"], int(row["epoch"]))
        rec = done_records[key]
        log_rows.append({k: rec[k] for k in fields})

    log_path = args.output / "recalibration_log.csv"
    tmp_log = log_path.with_suffix(".csv.tmp")
    with tmp_log.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)
    os.replace(tmp_log, log_path)

    summary = {
        "protocol": "step2c0_bn_recalibration_v1", "generated_utc": utc_now(),
        "frozen_cloud_haze_v2_sha256": frozen, "norm_stats_sha256": NORM_SHA256,
        "train_manifest_sha256": TRAIN_SHA256, "checkpoints": len(log_rows),
        "cache": None, "output": str(args.output), "log": str(log_path),
        "all_params_bitwise_unchanged": all(r["max_abs_param_diff"] == 0.0 for r in log_rows),
        "batched_single_pass": True,
    }
    write_json(args.output / "recalibration_summary.json", summary)
    print(json.dumps({key: summary[key] for key in
                      ("checkpoints", "all_params_bitwise_unchanged", "output")}), flush=True)


if __name__ == "__main__":
    main()
