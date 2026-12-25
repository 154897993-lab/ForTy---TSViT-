"""Step 2C-0 zero-training BatchNorm recalibration over the frozen train_20k.

Protocol (P1 v7.3 Step 2C-0):
  - model.eval(); only BatchNorm2d modules switched to train();
  - reset_running_stats(); momentum=None (cumulative average over one pass);
  - one full forward pass over the clean view of train_20k.csv (20,000 tiles,
    batch_size=32 -> 625 batches, deterministic order, no cloud, no augmentation);
  - assert every BN num_batches_tracked == 625, stats finite and changed, all
    learnable parameters bitwise identical; restore momentum=0.1; model.eval();
  - save a new checkpoint with a ``recalibration`` provenance block.

Optionally the standardized clean tensors are cached once as an exact float32
memmap so the 36 per-checkpoint passes do not re-decompress the tar records.
The cache is verified batch-exact against the live dataset before use and the
first checkpoint is optionally re-run live to prove identical BN statistics.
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

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
CLOUD_SHA256 = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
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


def make_dataset(norm: NormStats) -> ForTyV72Dataset:
    return ForTyV72Dataset(
        INPUTS / "train_20k.csv", "train", norm, mode="clean", augment_geom=False,
        storage="tar_npz", scale_mode="reflectance", data_root=DATA_ROOT,
        allow_test=False, verify_sha256=False,
    )


def loader(dataset, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                      pin_memory=False, drop_last=False, prefetch_factor=4)


def build_cache(cache_path: Path, norm: NormStats, workers: int) -> dict:
    """One deterministic pass over the live dataset into a float32 memmap."""
    dataset = make_dataset(norm)
    if len(dataset) != SAMPLES:
        raise RuntimeError(f"train_20k has {len(dataset)} rows, expected {SAMPLES}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    array = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32,
                                      shape=(SAMPLES, 4, 128, 128, 10))
    position = 0
    try:
        for batch in loader(dataset, BATCH_SIZE, workers):
            x = batch["s2_clean"].numpy()
            array[position:position + x.shape[0]] = x
            position += x.shape[0]
    finally:
        array.flush()
        del array
        dataset.close()
    if position != SAMPLES:
        raise RuntimeError(f"cache wrote {position} samples, expected {SAMPLES}")
    return {"path": str(cache_path), "samples": position, "bytes": cache_path.stat().st_size,
            "elapsed_seconds": time.perf_counter() - started, "dtype": "float32"}


def verify_cache(cache_path: Path, norm: NormStats, batches: int = 3, workers: int = 4) -> dict:
    """Prove the memmap is batch-exact against the live pipeline."""
    array = np.load(cache_path, mmap_mode="r")
    if array.shape != (SAMPLES, 4, 128, 128, 10) or array.dtype != np.float32:
        raise RuntimeError(f"Unexpected cache layout: {array.shape} {array.dtype}")
    dataset = make_dataset(norm)
    checked = 0
    position = 0
    try:
        for batch in loader(dataset, BATCH_SIZE, workers):
            x = batch["s2_clean"].numpy()
            cached = np.asarray(array[position:position + x.shape[0]])
            if x.shape[0] != cached.shape[0] or not np.array_equal(x, cached):
                raise RuntimeError(f"Cache mismatch at offset {position}")
            position += x.shape[0]
            checked += 1
            if checked >= batches:
                break
    finally:
        dataset.close()
    return {"verified_batches": checked, "verified_samples": position,
            "exact_match": True, "batch_size": BATCH_SIZE}


@torch.inference_mode()
def bn_pass(model: nn.Module, batches, device: torch.device) -> int:
    """Reset BN stats, run one clean pass with momentum=None, return batch count."""
    model.eval()
    bns = [(name, module) for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)]
    if len(bns) != BN_LAYERS:
        raise RuntimeError(f"Found {len(bns)} BatchNorm2d modules, expected {BN_LAYERS}")
    momenta = {name: module.momentum for name, module in bns}
    for _, module in bns:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    count = 0
    for x in batches:
        optical = flatten_s2(x).to(device)
        logits = model(optical)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Non-finite logits during BN recalibration")
        count += 1
    for name, module in bns:
        module.momentum = momenta[name]
    model.eval()
    return count


def cache_batch_iter(cache_path: Path, batch_size: int):
    array = np.load(cache_path, mmap_mode="r")
    for start in range(0, SAMPLES, batch_size):
        block = np.array(array[start:start + batch_size], dtype=np.float32, copy=True)
        yield torch.from_numpy(block)


def live_batch_iter(norm: NormStats, workers: int):
    dataset = make_dataset(norm)
    try:
        for batch in loader(dataset, BATCH_SIZE, workers):
            yield batch["s2_clean"]
    finally:
        dataset.close()


def recalibrate_one(row: dict, args, norm: NormStats) -> dict:
    source = Path(row["checkpoint"])
    if file_sha256(source) != row["sha256"]:
        raise RuntimeError(f"Checkpoint hash changed since manifest: {source}")
    model, checkpoint = load_checkpoint(source, norm.sha256, group=row["group"])
    if int(checkpoint["seed"]) != int(row["seed"]) or int(checkpoint["epoch"]) != int(row["epoch"]):
        raise RuntimeError(f"Checkpoint identity mismatch: {source}")
    device = torch.device(args.device)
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

    started = time.perf_counter()
    if args.cache is not None:
        batches = cache_batch_iter(args.cache, BATCH_SIZE)
        data_source = f"cache:{args.cache}"
    else:
        batches = live_batch_iter(norm, args.workers)
        data_source = "live_dataset"
    count = bn_pass(model, batches, device)
    elapsed = time.perf_counter() - started
    if count != BATCHES:
        raise RuntimeError(f"{source}: {count} batches, expected {BATCHES}")

    # --- hard assertions required by P1 v7.3 Step 2C-0 ---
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
        "precision": "float32", "device": str(device), "data_source": data_source,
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
    # state_dict keys are flat module paths; compare against the saved tensors directly
    for name in (name for name, _ in bns):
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
        "data_source": data_source, "elapsed_seconds": elapsed,
        "bn": bn_report, "created_utc": utc_now(),
    }
    write_json(args.records / f"{row['run_id']}_epoch_{int(row['epoch']):02d}.json", record)
    del model
    torch.cuda.empty_cache()
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=WORK / "00_stage" / "weights_manifest_2c0.csv")
    parser.add_argument("--output", type=Path, default=WORK / "01_recal")
    parser.add_argument("--records", type=Path, default=WORK / "01_recal" / "records")
    parser.add_argument("--cache", type=Path, default=Path("/opt/dlami/nvme/paper1-v72-step2c0-cache/train_clean_20k_f32.npy"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--cache-verify-batches", type=int, default=3)
    parser.add_argument("--cross-check-live", action="store_true",
                        help="Re-run the first checkpoint from the live dataset and compare BN stats")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--only", default=None, help="Comma-separated run_id list for a smoke test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.records.mkdir(parents=True, exist_ok=True)
    if args.no_cache:
        args.cache = None

    frozen = require_frozen_cloud()
    norm = NormStats.from_json(INPUTS / "norm_stats.json", expected_sha256=NORM_SHA256)
    if file_sha256(INPUTS / "train_20k.csv") != TRAIN_SHA256:
        raise RuntimeError("train_20k.csv hash changed")
    rows = load_manifest(args.manifest)
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        rows = [row for row in rows if row["run_id"] in wanted]
    if not rows:
        raise RuntimeError("No checkpoints selected")

    cache_info = None
    if args.cache is not None:
        if not args.cache.exists():
            print(f"[cache] building {args.cache} from the live dataset", flush=True)
            cache_info = build_cache(args.cache, norm, args.workers)
            print(f"[cache] built {cache_info['bytes'] / 1e9:.1f} GB in "
                  f"{cache_info['elapsed_seconds']:.0f} s", flush=True)
        else:
            cache_info = {"path": str(args.cache), "samples": SAMPLES,
                          "bytes": args.cache.stat().st_size, "dtype": "float32", "reused": True}
        if args.cache_verify_batches > 0:
            check = verify_cache(args.cache, norm, batches=args.cache_verify_batches, workers=args.workers)
            cache_info["verification"] = check
            print(f"[cache] verified batch-exact: {check}", flush=True)

    log_path = args.output / "recalibration_log.csv"
    fields = ("run_id", "group", "seed", "epoch", "source_checkpoint", "source_sha256",
              "recalibrated_checkpoint", "recalibrated_sha256", "samples", "batches",
              "bn_modules", "max_abs_param_diff", "elapsed_seconds", "created_utc")
    log_rows = []
    started = time.perf_counter()
    for index, row in enumerate(rows):
        print(f"[recal] {index + 1}/{len(rows)} {row['run_id']} epoch {row['epoch']}", flush=True)
        record = recalibrate_one(row, args, norm)
        log_rows.append({key: record[key] for key in fields})
        mean_elapsed = (time.perf_counter() - started) / (index + 1)
        print(f"[recal] ok {row['run_id']} epoch {row['epoch']}: "
              f"{record['elapsed_seconds']:.1f} s, sha {record['recalibrated_sha256'][:16]}..., "
              f"ETA {(len(rows) - index - 1) * mean_elapsed / 60:.1f} min", flush=True)
        with log_path.open("w", encoding="utf8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(log_rows)

    if args.cross_check_live and args.cache is not None:
        first = rows[0]
        print(f"[cross-check] re-running {first['run_id']} epoch {first['epoch']} from live dataset", flush=True)
        live_args = argparse.Namespace(**vars(args))
        live_args.cache = None
        live_args.output = args.output / "_live_cross_check"
        live_args.records = args.records / "_live_cross_check"
        live_args.output.mkdir(parents=True, exist_ok=True)
        live_args.records.mkdir(parents=True, exist_ok=True)
        live = recalibrate_one(first, live_args, norm)
        cached_record = json.loads(
            (args.records / f"{first['run_id']}_epoch_{int(first['epoch']):02d}.json").read_text(encoding="utf8"))
        if live["bn"] != cached_record["bn"]:
            raise RuntimeError("Cross-check failed: live and cached BN statistics differ")
        write_json(args.output / "cross_check_live.json",
                   {"run_id": first["run_id"], "epoch": int(first["epoch"]), "match": True,
                    "live_source": "live_dataset", "cached_source": str(args.cache),
                    "recalibrated_sha256": live["recalibrated_sha256"]})
        print("[cross-check] identical BN statistics from live dataset and cache", flush=True)

    summary = {
        "protocol": "step2c0_bn_recalibration_v1", "generated_utc": utc_now(),
        "frozen_cloud_haze_v2_sha256": frozen, "norm_stats_sha256": NORM_SHA256,
        "train_manifest_sha256": TRAIN_SHA256, "checkpoints": len(log_rows),
        "cache": cache_info, "output": str(args.output), "log": str(log_path),
        "all_params_bitwise_unchanged": all(r["max_abs_param_diff"] == 0.0 for r in log_rows),
    }
    write_json(args.output / "recalibration_summary.json", summary)
    print(json.dumps({key: summary[key] for key in
                      ("checkpoints", "all_params_bitwise_unchanged", "output")}))


if __name__ == "__main__":
    main()
