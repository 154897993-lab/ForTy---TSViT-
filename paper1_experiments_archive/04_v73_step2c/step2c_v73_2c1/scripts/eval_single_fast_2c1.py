"""Fast 4-worker parallel S0 + S1-S3 evaluation for a single Step 2C-1 checkpoint (NO SCG).

Produces exact eval_v72.py outputs (eval_summary.json, block_confusions.csv,
metrics.csv, scene_summary.csv) using stock write_evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c1")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"

sys.path.insert(0, str(REPO))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_v72 import SCENARIOS, write_evaluation  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import eval_metadata, load_checkpoint, require_frozen_cloud, validation_data  # noqa: E402
from v72_metrics import BOUNDARY_RADIUS, ECE_BINS, Metrics  # noqa: E402


OFFSETS = [(dy, dx) for dy in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1)
           for dx in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1)
           if dy * dy + dx * dx <= BOUNDARY_RADIUS ** 2]


def _shifted_pair_3d(h: int, w: int, dy: int, dx: int):
    a = (slice(None), slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx)))
    b = (slice(None), slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx)))
    return a, b


def gpu_boundary_labels(labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    _, h, w = labels.shape
    edges = torch.zeros_like(valid, dtype=torch.bool)
    for dy, dx in ((1, 0), (0, 1)):
        a, b = _shifted_pair_3d(h, w, dy, dx)
        changed = (labels[a] != labels[b]) & valid[a] & valid[b]
        edges[a] |= changed
        edges[b] |= changed
    return torch.where(edges, labels, torch.zeros_like(labels))


def gpu_boundary_counts(pred: torch.Tensor, target_b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    p = gpu_boundary_labels(pred, valid)
    t = target_b
    _, h, w = p.shape
    p_hit = torch.zeros_like(valid, dtype=torch.bool)
    t_hit = torch.zeros_like(valid, dtype=torch.bool)
    for dy, dx in OFFSETS:
        a, b = _shifted_pair_3d(h, w, dy, dx)
        match = (p[a] != 0) & (p[a] == t[b])
        p_hit[a] |= match
        t_hit[b] |= match
    return torch.stack([
        torch.bincount(p.reshape(-1), minlength=9)[1:],
        torch.bincount(t.reshape(-1), minlength=9)[1:],
        torch.bincount(p[p_hit], minlength=9)[1:],
        torch.bincount(t[t_hit], minlength=9)[1:],
    ])


class FastMetricsGPU:
    def __init__(self, device: torch.device):
        self.confusion = np.zeros((9, 9), dtype=np.int64)
        self.blocks = defaultdict(lambda: np.zeros((9, 9), dtype=np.int64))
        self.boundaries = torch.zeros((4, 8), dtype=torch.int64, device=device)
        self.bin_count = torch.zeros(ECE_BINS, dtype=torch.int64, device=device)
        self.bin_correct = torch.zeros(ECE_BINS, dtype=torch.int64, device=device)
        self.bin_confidence = torch.zeros(ECE_BINS, dtype=torch.float64, device=device)

    def add_batch(self, pred, conf, label, valid, target_b, block_ids, sample_offsets):
        bsz = pred.shape[0]
        idx = sample_offsets + 9 * label + pred
        cms = torch.bincount(idx[valid], minlength=bsz * 81).reshape(bsz, 9, 9).cpu().numpy()
        self.confusion += cms.sum(axis=0)
        for i, block in enumerate(block_ids):
            self.blocks[block] += cms[i]
        self.boundaries += gpu_boundary_counts(pred, target_b, valid)
        c = conf[valid].to(torch.float64)
        bins = torch.clamp((c * ECE_BINS).to(torch.int64), max=ECE_BINS - 1)
        self.bin_count += torch.bincount(bins, minlength=ECE_BINS)
        correct = (pred[valid] == label[valid]).to(torch.int64)
        self.bin_correct += torch.bincount(bins, weights=correct, minlength=ECE_BINS).to(torch.int64)
        self.bin_confidence += torch.bincount(bins, weights=c, minlength=ECE_BINS)

    def to_stock_metrics(self) -> Metrics:
        m = Metrics()
        m.confusion = self.confusion.copy()
        m.blocks = defaultdict(lambda: np.zeros((9, 9), dtype=np.int64),
                               {k: v.copy() for k, v in self.blocks.items()})
        m.boundaries = self.boundaries.cpu().numpy()
        m.bin_count = self.bin_count.cpu().numpy()
        m.bin_correct = self.bin_correct.cpu().numpy()
        m.bin_confidence = self.bin_confidence.cpu().numpy()
        return m


class CloudScenesDataset(Dataset):
    def __init__(self, base_ds, norm: NormStats):
        self.base_ds = base_ds
        self.norm = norm

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[idx]
        sid = item["id"]
        x_ref = item["s2_clean_ref"].numpy() if isinstance(item["s2_clean_ref"], torch.Tensor) else item["s2_clean_ref"]
        obs = item["obs_mask"].numpy() if isinstance(item["obs_mask"], torch.Tensor) else item["obs_mask"]
        s2_c = item["s2_clean"].numpy() if isinstance(item["s2_clean"], torch.Tensor) else item["s2_clean"]
        views = [np.ascontiguousarray(np.transpose(s2_c, (0, 3, 1, 2))).reshape(40, 128, 128)]
        for scene, cloud_seed in SCENARIOS[1:]:
            cloudy = cloud.apply_eval_scene(
                x_ref, sid, scene, cloud_seed,
                alpha_op=cloud.MAIN_ALPHA,
                target_coverage=cloud.DEFAULT_EVAL_COVERAGE,
                obs_mask=obs,
            )
            z = self.norm.standardize_with_obs_mask(cloudy.x_cloud, obs)
            views.append(np.ascontiguousarray(np.transpose(z, (0, 3, 1, 2))).reshape(40, 128, 128))
        return {
            "id": sid,
            "label_raw": item["label_raw"],
            "valid_mask": item["valid_mask"],
            "views": np.stack(views, axis=0),
        }


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    require_frozen_cloud()
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("validation_manifest.csv hash changed")
    device = torch.device(args.device)

    data_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats,
                     data_root=args.data_root, storage="tar_npz", scale_mode="reflectance",
                     skip_sha256_check=True, batch_size=args.batch_size, workers=args.workers,
                     device=args.device)
    norm, base_dataset, blocks = validation_data(data_args, need_blocks=True)
    expected = len(base_dataset)

    model, checkpoint = load_checkpoint(args.checkpoint, norm.sha256)
    model.to(device).eval()
    meta_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats, checkpoint=args.checkpoint)
    meta = eval_metadata(meta_args, checkpoint, "cloud_haze_v2")
    metrics = {key: FastMetricsGPU(device) for key in SCENARIOS}

    loader = DataLoader(CloudScenesDataset(base_dataset, norm), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=False, prefetch_factor=1)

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
            views = batch["views"]
            for s_idx, scen_key in enumerate(SCENARIOS):
                optical = views[:, s_idx].to(device, non_blocking=True)
                logits = model(optical)
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError(f"Non-finite logits on {scen_key}")
                conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                metrics[scen_key].add_batch(idx_pred + 1, conf, label, valid, target_b, block_ids, sample_offsets)
            seen += bsz
            if (batch_idx + 1) % 200 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[eval-2c1] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    elapsed = time.perf_counter() - started
    stock_results = {k: v.to_stock_metrics() for k, v in metrics.items()}
    means = write_evaluation(args.output, meta, stock_results, samples=expected, elapsed=elapsed)
    print(json.dumps({"checkpoint": str(args.checkpoint), "samples": expected,
                      "elapsed_seconds": round(elapsed, 1), "metrics": means}, indent=2), flush=True)


if __name__ == "__main__":
    main()
