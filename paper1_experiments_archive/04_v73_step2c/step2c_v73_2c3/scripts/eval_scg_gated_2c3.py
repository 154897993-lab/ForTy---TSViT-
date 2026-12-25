"""Fast 4-worker SatelliteCloudGenerator evaluation for a Step 2C-3 gated adapter checkpoint.

Emits exact stock eval_scg_v72.py outputs:
  - scg_interface_check.json (passed=True, split=validation, official_test_accessed=False)
  - scg_block_summary.csv (4,989 1-degree block rows)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c3")
REPO = WORK / "repo"
SCRIPTS = WORK / "scripts"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SCG_ROWS = 4989

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPTS))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_scg_v72 import BLOCK_FILE, SCG_COMMIT, SCG_OPTIONS, block_rows, load_scg, scg_view  # noqa: E402
from eval_gated_fast_2c3 import Args, FastMetricsGPU, gpu_boundary_labels, load_gated_checkpoint  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    eval_metadata, require_frozen_cloud, validation_data, write_csv, write_json,
)
from v72_metrics import metric_definitions  # noqa: E402


class ScgScenesDataset(Dataset):
    def __init__(self, base_ds, norm: NormStats):
        self.base_ds = base_ds
        self.norm = norm
        self._add_cloud = None

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        if self._add_cloud is None:
            self._add_cloud, _ = load_scg()
        item = self.base_ds[idx]
        sid = item["id"]
        x = item["s2_clean_ref"].numpy() if isinstance(item["s2_clean_ref"], torch.Tensor) else item["s2_clean_ref"]
        o = item["obs_mask"].numpy() if isinstance(item["obs_mask"], torch.Tensor) else item["obs_mask"]
        views = []
        for seed in cloud.EVAL_CLOUD_SEEDS:
            y, season, _ = scg_view(self._add_cloud, x, o, sid, seed)
            z = self.norm.standardize_with_obs_mask(y, o)
            if (not np.array_equal(y[~o], x[~o]) or np.any(z[~o]) or not np.isfinite(z).all()
                or not np.array_equal(np.delete(y, season, axis=0), np.delete(x, season, axis=0))):
                raise ValueError("External generator violated the observation guard")
            views.append(np.ascontiguousarray(np.transpose(z, (0, 3, 1, 2))).reshape(40, 128, 128))
        return {
            "id": sid, "label_raw": item["label_raw"], "valid_mask": item["valid_mask"],
            "views": np.stack(views, axis=0),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    p.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check-samples", type=int, default=3)
    p.add_argument("--gate-threshold", type=float, default=0.0)
    args = p.parse_args()

    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    add_cloud, version = load_scg()
    device = torch.device(args.device)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, blocks = validation_data(data_args, need_blocks=True)
    expected = len(base_dataset)
    if expected != 19661:
        raise RuntimeError(f"Validation count mismatch: {expected}")

    checked = []
    for idx in range(args.check_samples):
        item = base_dataset[idx]
        sid = item["id"]
        x = item["s2_clean_ref"].numpy() if isinstance(item["s2_clean_ref"], torch.Tensor) else item["s2_clean_ref"]
        o = item["obs_mask"].numpy() if isinstance(item["obs_mask"], torch.Tensor) else item["obs_mask"]
        for seed in cloud.EVAL_CLOUD_SEEDS:
            y, season, mask = scg_view(add_cloud, x, o, sid, seed)
            again, same_season, second_mask = scg_view(add_cloud, x, o, sid, seed)
            delta = float(np.max(np.abs(y - again)))
            mask_delta = float(np.max(np.abs(mask - second_mask)))
            if same_season != season or delta != 0 or mask_delta != 0:
                raise ValueError("SatelliteCloudGenerator replay is not deterministic")
            checked.append({
                "sample_id": sid, "seed": seed, "season": cloud.SEASONS[season],
                "cloud_max_abs_delta": delta, "mask_max_abs_delta": mask_delta,
                "changed_observed_values": int(np.count_nonzero(y[o] != x[o])),
                "mask_max": float(mask.max()),
            })
    base_dataset.close()

    model, checkpoint = load_gated_checkpoint(args.checkpoint, norm.sha256)
    model.to(device).eval()
    if args.gate_threshold > 0.0:
        model.gate_threshold = float(args.gate_threshold)
    meta_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     checkpoint=args.checkpoint)
    meta = eval_metadata(meta_args, checkpoint, "SatelliteCloudGenerator")
    metrics = {cseed: FastMetricsGPU(device) for cseed in cloud.EVAL_CLOUD_SEEDS}

    loader = DataLoader(ScgScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)
    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for bidx, batch in enumerate(loader):
            ids = batch["id"].tolist()
            block_ids = [blocks[sid] for sid in ids]
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            bsz = label.shape[0]
            sample_offsets = (torch.arange(bsz, device=device, dtype=torch.int64) * 81)[:, None, None]
            target_b = gpu_boundary_labels(label, valid)
            views = batch["views"]
            for s_idx, cseed in enumerate(cloud.EVAL_CLOUD_SEEDS):
                optical = views[:, s_idx].to(device, non_blocking=True)
                logits = model(optical)
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError("Non-finite SCG logits")
                conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                metrics[cseed].add_batch(idx_pred + 1, conf, label, valid, target_b, block_ids, sample_offsets)
            seen += bsz
            if (bidx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                print(f"[scg-2c3] {seen}/{expected} ({el:.1f}s, {seen/max(el,1e-6):.1f} tiles/s)", flush=True)

    try:
        model(torch.zeros((1, 44, 128, 128), device=device))
    except ValueError:
        rejects_mask = True
    else:
        rejects_mask = False
    if not rejects_mask:
        raise ValueError("Model did not reject 44-channel input")

    stock_metrics = {cseed: m.to_stock_metrics() for cseed, m in metrics.items()}
    results = {str(cseed): m.report() for cseed, m in stock_metrics.items()}
    f1 = [row["forest_macro_f1"] for row in results.values()]
    rows = block_rows(stock_metrics)
    if len(rows) != SCG_ROWS:
        raise RuntimeError(f"Expected {SCG_ROWS} SCG rows, got {len(rows)}")

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / BLOCK_FILE, rows, tuple(rows[0].keys()))
    payload = {
        **meta,
        "scg_commit": SCG_COMMIT, "scg_version": version,
        "scenario": "one independent cloudy season; not an S1/S2/S3 replica",
        "cloud_options": SCG_OPTIONS, "eval_cloud_seeds": list(cloud.EVAL_CLOUD_SEEDS),
        "zero_finetuning": True, "passed": True, "finite_logits": True, "obs_zeroing_verified": True,
        "optical_input_channels": 40, "rejects_44_channel_input": rejects_mask,
        "samples": seen, "reproducibility": checked, "metrics": results,
        "metric_definitions": metric_definitions(),
        "mean_forest_macro_f1_across_cloud_seeds": float(np.mean(f1)) if None not in f1 else None,
        "block_unit": "1-degree block", "block_definition": "V==1 pixels grouped by manifest block_id",
        "block_summary": BLOCK_FILE, "block_count": len(rows),
        "reference_scg_metrics_match": False,
    }
    write_json(args.output / "scg_interface_check.json", payload)
    print(json.dumps({"checkpoint": str(args.checkpoint), "samples": seen, "blocks": len(rows),
                      "scg_mean_f1": round(payload["mean_forest_macro_f1_across_cloud_seeds"] * 100.0, 3)},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
