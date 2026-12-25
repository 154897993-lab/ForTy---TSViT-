"""Step 2C-0 stage verification (read-only).

Verifies the frozen inputs and all 36 Step 2A/2B checkpoints
(4 groups x 3 seeds x epochs 23/24/25), records file SHA-256 and training
provenance, and writes a manifest consumed by recalibrate_bn_2c0.py.

Never writes into the original Step 2A/2B directories.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}
GROUPS = ("A", "G", "DualSup", "CAC")
SEEDS = (20261113, 20261114, 20261115)
EPOCHS = (23, 24, 25)
CLOUD_SHA256 = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
EXPECT = {
    "train_20k.csv": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "validation_manifest.csv": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "norm_stats.json": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
    "val_2000.csv": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
}
BN_KEYS = ("running_mean", "running_var", "num_batches_tracked")


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "00_stage")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(REPO))
    import cloud_haze_v2 as cloud
    from forest_unet import MODEL_VERSION

    frozen_cloud = cloud.source_sha256()
    if frozen_cloud != CLOUD_SHA256:
        raise SystemExit(f"Frozen cloud engine mismatch: {frozen_cloud}")

    input_hashes = {}
    for name, expected in EXPECT.items():
        path = INPUTS / name
        digest = sha256_file(path)
        if digest != expected:
            raise SystemExit(f"Input hash mismatch for {name}: {digest}")
        input_hashes[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}

    with (INPUTS / "train_20k.csv").open(encoding="utf8") as fh:
        train_rows = sum(1 for _ in fh) - 1
    if train_rows != 20000:
        raise SystemExit(f"train_20k.csv has {train_rows} rows, expected 20000")

    rows = []
    for seed in SEEDS:
        for group in GROUPS:
            for epoch in EPOCHS:
                path = SEED_DIRS[seed] / "train" / group / f"epoch_{epoch:02d}.pt"
                if not path.is_file():
                    raise SystemExit(f"Missing checkpoint: {path}")
                digest = sha256_file(path)
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                if ckpt.get("format_version") != "v7.2":
                    raise SystemExit(f"{path}: format_version {ckpt.get('format_version')!r}")
                if ckpt.get("model_version") != MODEL_VERSION:
                    raise SystemExit(f"{path}: model_version {ckpt.get('model_version')!r}")
                if ckpt.get("group") != group or int(ckpt.get("seed")) != seed or int(ckpt.get("epoch")) != epoch:
                    raise SystemExit(f"{path}: group/seed/epoch mismatch "
                                     f"({ckpt.get('group')}, {ckpt.get('seed')}, {ckpt.get('epoch')})")
                prov = ckpt["provenance"]
                if prov.get("cloud_haze_v2_sha256") != CLOUD_SHA256:
                    raise SystemExit(f"{path}: cloud hash {prov.get('cloud_haze_v2_sha256')}")
                if prov.get("norm_stats_sha256") != EXPECT["norm_stats.json"]:
                    raise SystemExit(f"{path}: norm hash {prov.get('norm_stats_sha256')}")
                if prov.get("train_manifest_sha256") != EXPECT["train_20k.csv"]:
                    raise SystemExit(f"{path}: train manifest hash {prov.get('train_manifest_sha256')}")
                config = ckpt["model_config"]
                if config != {"in_channels": 40, "num_classes": 8, "base_channels": 16, "use_edge": False}:
                    raise SystemExit(f"{path}: unexpected model_config {config}")
                bn_layers = [k for k in ckpt["state_dict"] if k.endswith(".running_mean")]
                if len(bn_layers) != 18:
                    raise SystemExit(f"{path}: {len(bn_layers)} BatchNorm2d layers, expected 18")
                rows.append({
                    "run_id": f"{group}_seed{seed}", "group": group, "seed": seed, "epoch": epoch,
                    "checkpoint": str(path), "sha256": digest, "bytes": path.stat().st_size,
                    "bn_layers": len(bn_layers),
                    "cloud_haze_v2_sha256": prov.get("cloud_haze_v2_sha256"),
                    "norm_stats_sha256": prov.get("norm_stats_sha256"),
                    "train_manifest_sha256": prov.get("train_manifest_sha256"),
                    "git_commit": prov.get("git_commit"),
                    "global_step": int(ckpt.get("global_step", -1)),
                    "val_clean": ckpt.get("val_clean"),
                })
                print(f"[ok] {group:7s} seed {seed} epoch {epoch}: {digest[:16]}... "
                      f"cloud={prov.get('cloud_haze_v2_sha256')[:16]}...", flush=True)

    manifest = args.output / "weights_manifest_2c0.csv"
    fields = list(rows[0].keys())
    tmp = manifest.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, manifest)

    summary = {
        "generated_utc": utc_now(), "workdir": str(WORK), "repo_commit": "55aa0d506c5998301b301d57e55cf22d6e38e6c5",
        "inputs": input_hashes, "train_rows": train_rows,
        "checkpoint_count": len(rows), "groups": list(GROUPS), "seeds": list(SEEDS), "epochs": list(EPOCHS),
        "cloud_haze_v2_sha256": frozen_cloud,
        "all_cloud_hashes_locked": all(r["cloud_haze_v2_sha256"] == CLOUD_SHA256 for r in rows),
        "weights_manifest": str(manifest), "weights_manifest_sha256": sha256_file(manifest),
    }
    (args.output / "stage_verify_2c0.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"checkpoints": len(rows), "train_rows": train_rows,
                      "manifest_sha256": summary["weights_manifest_sha256"]}))


if __name__ == "__main__":
    main()
