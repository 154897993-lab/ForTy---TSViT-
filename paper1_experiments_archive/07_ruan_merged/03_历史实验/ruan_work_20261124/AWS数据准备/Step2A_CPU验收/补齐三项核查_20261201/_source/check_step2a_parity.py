"""Step 2A first-batch and initialization fingerprint for Ruan's comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import cloud_haze_v2 as cloud
from train_v72 import dataset_mode_for_group, git_head_commit, seed_everything, training_loader
from v72_data import ForTyV72Dataset, NormStats, file_sha256
from v72_eval_common import (
    RUN_GROUPS, VAL_FULL_COUNT, add_data_args, build_forest_unet, initialization_hashes,
    require_frozen_cloud, strict_rows, tensor_sha256, write_json,
)


TRAIN_SEED = 20261113
BATCH_SIZE = 32


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--monitor-val-manifest", type=Path)
    p.add_argument("--select-val-manifest", type=Path)
    p.add_argument("--output", type=Path, required=True, metavar="DIR")
    p.add_argument("--epochs", type=int, help="Agreed epoch count; omit while pending")
    p.add_argument("--kl-warmup-mode", choices=("epoch", "step"), default="epoch")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--peer-report", type=Path)
    p.add_argument("--smoke", action="store_true", help="Small fixture; never a production parity receipt")
    args = p.parse_args()
    cloud_sha = require_frozen_cloud()
    train_rows = strict_rows(args.train_manifest, "train")
    if not args.smoke and len(train_rows) != 20000:
        raise ValueError("Production parity requires the entire agreed 20k training manifest")
    if not args.smoke and not all((args.monitor_val_manifest, args.select_val_manifest, args.epochs)):
        raise ValueError("Production parity requires both validation manifests and the agreed epoch count")
    if args.epochs is not None and args.epochs < 3:
        raise ValueError("Epoch count must allow the three final candidates")
    contexts = {}
    for name in ("monitor_val_manifest", "select_val_manifest"):
        path = getattr(args, name)
        if path:
            rows = strict_rows(path, "validation")
            if name == "select_val_manifest" and not args.smoke and len(rows) != VAL_FULL_COUNT:
                raise ValueError(f"Production parity requires all {VAL_FULL_COUNT} selection rows")
        contexts[name + "_sha256"] = file_sha256(path) if path else None
    norm = NormStats.from_json(args.norm_stats)
    initial, batches = {}, {}
    for group in RUN_GROUPS:
        seed_everything(TRAIN_SEED, deterministic=True)
        initial[group] = initialization_hashes(build_forest_unet(16))
        mode = dataset_mode_for_group(group)
        if group not in ("DualSup", "CAC"):
            continue
        dataset = ForTyV72Dataset(
            args.train_manifest, "train", norm, mode=mode, train_seed=TRAIN_SEED,
            augment_geom=True, data_root=args.data_root, storage=args.storage, scale_mode=args.scale_mode,
            allow_test=False, verify_sha256=not args.skip_sha256_check,
        )
        batches[group] = next(iter(training_loader(dataset, 1, TRAIN_SEED, BATCH_SIZE, args.workers)))

    a, b = batches["DualSup"], batches["CAC"]
    if any(h != initial["A"] for h in initial.values()):
        raise ValueError("Groups differ in initial trunk or head")
    if not torch.equal(a["id"], b["id"]) or any(not torch.equal(a["geometry"][k], b["geometry"][k])
                                                  for k in a["geometry"]):
        raise ValueError("DualSup/CAC first-batch IDs or augmentation geometry differ")
    for key in ("s2_clean", "obs_mask", "valid_mask", "target"):
        if not torch.equal(a[key], b[key]):
            raise ValueError(f"First-batch {key} differs")
    errors = {key: float((a[key]-b[key]).abs().max()) for key in ("soft_mask", "s2_cloud")}
    if any(errors.values()):
        raise ValueError(f"DualSup/CAC cloud views differ: {errors}")
    first_ids = a["id"].tolist()
    cloud_params = [cloud.sample_training_cloud_params(TRAIN_SEED, 1, sid) for sid in first_ids]
    if not bool(a["soft_mask"].any()):
        raise ValueError("First batch contains no cloud pixels; parity of cloud rendering is unverified")
    report = {
        "purpose": "interface_smoke" if args.smoke else "production_inputs",
        "git_commit": git_head_commit(full=True), "cloud_haze_v2_sha256": cloud_sha,
        "train_manifest_sha256": file_sha256(args.train_manifest),
        "norm_stats_sha256": norm.sha256, **contexts,
        "configuration": {"epochs": args.epochs, "seed": TRAIN_SEED, "batch_size": BATCH_SIZE,
                          "base_channels": 16, "precision": "float32", "lr": 1e-3, "lr_min": 1e-5,
                          "lr_warmup_epochs": 1.0, "kl_warmup_epochs": 2.0,
                          "kl_warmup_mode": args.kl_warmup_mode, "forward_order": ["clean", "cloud"]},
        "initialization": initial, "epoch": 1, "batch_index": 0, "sample_ids": first_ids,
        "geometry": [{k: int(v[i]) for k, v in a["geometry"].items()} for i in range(len(first_ids))],
        "training_cloud_params": cloud_params,
        "soft_mask_sha256": {group: tensor_sha256(batch["soft_mask"]) for group, batch in batches.items()},
        "cloud_tensor_sha256": {group: tensor_sha256(batch["s2_cloud"]) for group, batch in batches.items()},
        "dualsup_cac_cloud_max_abs_delta": errors["s2_cloud"],
        "dualsup_cac_mask_max_abs_delta": errors["soft_mask"],
        "official_test_accessed": False, "passed": True,
    }
    if args.peer_report:
        peer = json.loads(args.peer_report.read_text(encoding="utf8"))
        keys = ("purpose", "git_commit", "cloud_haze_v2_sha256", "train_manifest_sha256", "norm_stats_sha256",
                *contexts, "configuration", "initialization", "sample_ids", "geometry", "soft_mask_sha256",
                "cloud_tensor_sha256", "dualsup_cac_cloud_max_abs_delta", "dualsup_cac_mask_max_abs_delta")
        mismatches = [key for key in keys if peer.get(key) != report[key]]
        if mismatches or peer.get("passed") is not True:
            raise ValueError(f"Peer Step 2A parity failed: {mismatches}")
        report["peer_report_sha256"] = file_sha256(args.peer_report)
    write_json(args.output / "step2a_parity_check.json", report)
    print(json.dumps({"passed": True, "samples_checked": len(first_ids), "purpose": report["purpose"]}))


if __name__ == "__main__":
    main()
