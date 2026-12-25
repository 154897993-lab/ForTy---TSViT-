"""Single-pass fast SatelliteCloudGenerator evaluation for all 12 Step 2C-0 selections.

Generates the 3 independent SCG cloudy seeds ONCE per tile in parallel across
DataLoader workers (exact same scg_view + obs guard checks as eval_scg_v72.py),
evaluates all 12 selected models on GPU in one pass, and writes the exact
scg_interface_check.json and scg_block_summary.csv (4,989 rows) for each model.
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

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
SCG_ROWS = 4989

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / "scripts"))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_scg_v72 import BLOCK_FILE, SCG_COMMIT, SCG_OPTIONS, block_rows, load_scg, scg_view  # noqa: E402
from eval_and_beta_fast_2c0 import FastMetricsGPU, gpu_boundary_labels  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    eval_metadata, load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json,
)
from v72_metrics import metric_definitions  # noqa: E402


class ScgScenesDataset(Dataset):
    """Wraps ForTyV72Dataset to generate all 3 SCG seeds inside DataLoader workers."""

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
            "id": sid,
            "label_raw": item["label_raw"],
            "valid_mask": item["valid_mask"],
            "views": np.stack(views, axis=0),  # (3, 40, 128, 128) float32
        }


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=WORK / "02_s0_scan" / "selection_2c0.json")
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-samples", type=int, default=3)
    args = parser.parse_args()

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

    # Exact reproducibility check on first check_samples (matches stock eval_scg_v72.py)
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
    if not checked or any(not row["changed_observed_values"] for row in checked):
        raise ValueError("Nontrivial cloud interface check failed")
    base_dataset.close()

    selections = sorted(read_json(args.selection)["selections"], key=lambda r: (r["group"], r["seed"]))
    if len(selections) != 12:
        raise RuntimeError(f"Expected 12 selections, got {len(selections)}")

    model_entries = []
    for row in selections:
        group, seed, epoch = row["group"], int(row["seed"]), int(row["selected_epoch"])
        ckpt_path = Path(row["checkpoint"])
        model, checkpoint = load_checkpoint(ckpt_path, norm.sha256, group=group)
        model.to(device).eval()
        meta_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats, checkpoint=ckpt_path)
        meta = eval_metadata(meta_args, checkpoint, "SatelliteCloudGenerator")
        run_id = f"{group}_seed{seed}_epoch{epoch:02d}"
        model_entries.append({
            "run_id": run_id, "group": group, "seed": seed, "epoch": epoch,
            "model": model, "meta": meta,
            "metrics": {cseed: FastMetricsGPU(device) for cseed in cloud.EVAL_CLOUD_SEEDS},
        })

    scg_ds = ScgScenesDataset(base_dataset, norm)
    loader = DataLoader(scg_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=False, prefetch_factor=1)

    print(f"[scg-fast] 12 models on {device}, {expected} samples, "
          f"batch_size={args.batch_size}, workers={args.workers}", flush=True)

    started = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            ids = batch["id"].tolist()
            block_ids = [blocks[sid] for sid in ids]
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            bsz = label.shape[0]
            sample_offsets = (torch.arange(bsz, device=device, dtype=torch.int64) * 81)[:, None, None]
            target_b = gpu_boundary_labels(label, valid)

            views = batch["views"]  # [B, 3, 40, 128, 128]
            for s_idx, cseed in enumerate(cloud.EVAL_CLOUD_SEEDS):
                optical = views[:, s_idx].to(device, non_blocking=True)
                for entry in model_entries:
                    logits = entry["model"](optical)
                    if not bool(torch.isfinite(logits).all()):
                        raise RuntimeError(f"Non-finite SCG logits for {entry['run_id']}")
                    conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                    pred = idx_pred + 1
                    entry["metrics"][cseed].add_batch(
                        pred, conf, label, valid, target_b, block_ids, sample_offsets
                    )

            seen += bsz
            if (batch_idx + 1) % 50 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[scg-fast] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    if seen != expected:
        raise RuntimeError(f"Scanned {seen} samples, expected {expected}")
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("Validation manifest changed during SCG evaluation")
    elapsed = time.perf_counter() - started
    print(f"[scg-fast] finished all 12 SCG evaluations in {elapsed:.1f}s", flush=True)

    for entry in model_entries:
        model = entry["model"]
        try:
            model(torch.zeros((1, 44, 128, 128), device=device))
        except ValueError:
            rejects_mask = True
        else:
            rejects_mask = False
        if not rejects_mask:
            raise ValueError(f"{entry['run_id']}: did not reject 44-channel input")

        stock_metrics = {cseed: m.to_stock_metrics() for cseed, m in entry["metrics"].items()}
        results = {str(cseed): m.report() for cseed, m in stock_metrics.items()}
        f1 = [row["forest_macro_f1"] for row in results.values()]
        rows = block_rows(stock_metrics)
        if len(rows) != SCG_ROWS:
            raise RuntimeError(f"{entry['run_id']}: expected {SCG_ROWS} SCG block rows, got {len(rows)}")

        out_dir = WORK / "04_scg" / entry["run_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        fields = tuple(rows[0].keys())
        write_csv(out_dir / BLOCK_FILE, rows, fields)
        payload = {
            **entry["meta"],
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
        write_json(out_dir / "scg_interface_check.json", payload)
        print(f"[scg-out] {entry['run_id']}: mean_F1={payload['mean_forest_macro_f1_across_cloud_seeds']:.4f}, blocks={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
