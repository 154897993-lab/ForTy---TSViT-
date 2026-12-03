"""Shared, validation-only v7.2 evaluation inputs and provenance."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import cloud_haze_v2 as cloud
from forest_unet import ForestUNet, MODEL_VERSION
from forty_adapter import flatten_s2
from v72_data import ForTyV72Dataset, NormStats, file_sha256, read_v72_manifest


CLOUD_SHA256 = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
# All groups accepted by the S0-S3 and SCG evaluation entries. Step 2C adds the
# five auxiliary-loss groups; the 2A/2B entries remain a strict subset.
RUN_GROUPS = ("A", "G", "DualSup", "CAC", "U-CAC", "M-CAC", "P-CAC", "VF-CAC", "Mask-CE")
VAL_FULL_COUNT = 19661


def require_frozen_cloud():
    digest = cloud.source_sha256()
    if digest != CLOUD_SHA256:
        raise ValueError(f"Frozen cloud engine SHA-256 mismatch: {digest}")
    return digest


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def strict_rows(path, split):
    rows = read_v72_manifest(path, allow_test=False)
    if any(row["split"] != split for row in rows):
        raise ValueError(f"All manifest rows must belong to {split}: {path}")
    return rows


def add_data_args(parser, *, required=True):
    parser.add_argument("--data-root", type=Path, required=required)
    parser.add_argument("--norm-stats", type=Path, required=required)
    parser.add_argument("--storage", choices=("auto", "tar_npz", "npz", "tfrecord"), default="auto")
    parser.add_argument("--scale-mode", choices=("reflectance", "dn"), default="reflectance")
    parser.add_argument("--skip-sha256-check", action="store_true", help="Use only after staging SHA-256 verification")


def add_validation_args(parser, *, required=True):
    parser.add_argument("--val-manifest", type=Path, required=required)
    add_data_args(parser, required=required)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")


def validation_data(args, *, need_blocks=True):
    require_frozen_cloud()
    norm = NormStats.from_json(args.norm_stats)
    rows = strict_rows(args.val_manifest, "validation")
    blocks = {}
    if need_blocks:
        for row in rows:
            block = row.get("block_id", "")
            try:
                lat, lon = map(int, block.split(":"))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"Sample {row['sample_id']} has invalid 1-degree block_id: {block!r}") from exc
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Invalid 1-degree block_id {block!r}")
            blocks[row["sample_id"]] = block
    dataset = ForTyV72Dataset(
        args.val_manifest, "validation", norm, mode="clean", augment_geom=False,
        storage=args.storage, scale_mode=args.scale_mode, data_root=args.data_root,
        allow_test=False, verify_sha256=not args.skip_sha256_check,
    )
    return norm, dataset, blocks


def evaluation_loader(dataset, args):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=torch.device(args.device).type == "cuda")


def tensor_sha256(value):
    array = value.detach().cpu().contiguous().numpy() if isinstance(value, torch.Tensor) else np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def initialization_hashes(model):
    hashes = {"trunk": hashlib.sha256(), "head": hashlib.sha256()}
    for name, value in sorted(model.state_dict().items()):
        key = "head" if name.startswith("head.") else "trunk"
        header = (name, str(value.dtype), list(value.shape))
        hashes[key].update(json.dumps(header, separators=(",", ":")).encode() + b"\n")
        hashes[key].update(value.detach().cpu().contiguous().numpy().tobytes(order="C"))
    return {f"initial_{key}_sha256": digest.hexdigest() for key, digest in hashes.items()}


def build_forest_unet(base_channels):
    return ForestUNet(in_channels=40, num_classes=8, base_channels=base_channels, use_edge=False)


def load_checkpoint(path, norm_sha256, *, group=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != "v7.2" or checkpoint.get("model_version") != MODEL_VERSION:
        raise ValueError(f"Expected a v7.2 ForestUNet checkpoint: {path}")
    prov = checkpoint["provenance"]
    if prov.get("cloud_haze_v2_sha256") != require_frozen_cloud():
        raise ValueError("Checkpoint cloud hash differs from the frozen engine")
    if prov.get("norm_stats_sha256") != norm_sha256:
        raise ValueError("Checkpoint normalization hash differs from the supplied file")
    if group is not None and checkpoint.get("group") != group:
        raise ValueError(f"Checkpoint group is {checkpoint.get('group')!r}, expected {group!r}")
    config = checkpoint["model_config"]
    model = build_forest_unet(config["base_channels"])
    if model.config() != config:
        raise ValueError("Checkpoint must use the shared 40-channel optical ForestUNet")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint


def infer(model, standardized_s2, device):
    optical = flatten_s2(torch.as_tensor(standardized_s2)).to(device, non_blocking=True)
    logits = model(optical)
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite logits during validation")
    return logits


def eval_metadata(args, checkpoint, generator):
    return {
        "generator": generator, "split": "validation", "official_test_accessed": False,
        "val_manifest_sha256": file_sha256(args.val_manifest), "norm_stats_sha256": file_sha256(args.norm_stats),
        "cloud_haze_v2_sha256": require_frozen_cloud(),
        "checkpoint_sha256": file_sha256(args.checkpoint), "group": checkpoint["group"],
        "train_seed": checkpoint["seed"], "training_provenance": checkpoint["provenance"],
    }
