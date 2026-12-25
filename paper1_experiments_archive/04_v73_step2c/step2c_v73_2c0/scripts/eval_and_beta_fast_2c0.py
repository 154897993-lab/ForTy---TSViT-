"""Single-pass fast evaluation for Step 2C-0:
  - Full eval_v72.py outputs for all 12 selected recalibrated checkpoints
    (03_eval/<group>_seed<seed>_epoch<epoch>/{eval_summary.json, block_confusions.csv,
     metrics.csv, scene_summary.csv})
  - Full U-CAC beta interpolation scan for 3 seeds x 5 betas
    (05_beta/ucac_beta_scan.{csv,json})

Generates S1/S2/S3 x 3 cloud seeds ONCE per tile in parallel across DataLoader
workers, runs all 12 models + 12 non-unit U-CAC beta configs on GPU, and uses a
GPU-vectorized Metrics accumulator verified exact against stock v72_metrics.Metrics
on the first batch.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c0")
REPO = WORK / "repo"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA_ROOT = Path("/opt/dlami/nvme/paper1-v72-step2a/data_npz")
SEED_DIRS = {
    20261113: Path("/home/ubuntu/paper1-v72/step2a_seed20261113"),
    20261114: Path("/home/ubuntu/paper1-v72/step2b_seed20261114"),
    20261115: Path("/home/ubuntu/paper1-v72/step2b_seed20261115"),
}
VAL_SHA256 = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)

sys.path.insert(0, str(REPO))
import cloud_haze_v2 as cloud  # noqa: E402
from eval_v72 import SCENARIOS, scenario_key, write_evaluation  # noqa: E402
from metrics_reference import summarize  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import (  # noqa: E402
    eval_metadata, load_checkpoint, require_frozen_cloud, validation_data, write_csv, write_json,
)
from v72_metrics import BOUNDARY_RADIUS, ECE_BINS, Metrics  # noqa: E402


OFFSETS = [(dy, dx) for dy in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1)
           for dx in range(-BOUNDARY_RADIUS, BOUNDARY_RADIUS + 1)
           if dy * dy + dx * dx <= BOUNDARY_RADIUS ** 2]


def _shifted_pair_3d(h: int, w: int, dy: int, dx: int):
    a = (slice(None), slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx)))
    b = (slice(None), slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx)))
    return a, b


def gpu_boundary_labels(labels: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Batch version of v72_metrics.boundary_labels on GPU. labels: [B, H, W] int64."""
    _, h, w = labels.shape
    edges = torch.zeros_like(valid, dtype=torch.bool)
    for dy, dx in ((1, 0), (0, 1)):
        a, b = _shifted_pair_3d(h, w, dy, dx)
        changed = (labels[a] != labels[b]) & valid[a] & valid[b]
        edges[a] |= changed
        edges[b] |= changed
    return torch.where(edges, labels, torch.zeros_like(labels))


def gpu_boundary_counts(pred: torch.Tensor, target_b: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Batch version of v72_metrics.boundary_counts on GPU, returning [4, 8] int64."""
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
    """GPU-accelerated exact equivalent of v72_metrics.Metrics."""

    def __init__(self, device: torch.device):
        self.device = device
        self.confusion = np.zeros((9, 9), dtype=np.int64)
        self.blocks = defaultdict(lambda: np.zeros((9, 9), dtype=np.int64))
        self.boundaries = torch.zeros((4, 8), dtype=torch.int64, device=device)
        self.bin_count = torch.zeros(ECE_BINS, dtype=torch.int64, device=device)
        self.bin_correct = torch.zeros(ECE_BINS, dtype=torch.int64, device=device)
        self.bin_confidence = torch.zeros(ECE_BINS, dtype=torch.float64, device=device)

    def add_batch(self, pred: torch.Tensor, conf: torch.Tensor,
                  label: torch.Tensor, valid: torch.Tensor, target_b: torch.Tensor,
                  block_ids: list[str], sample_offsets: torch.Tensor) -> None:
        bsz = pred.shape[0]
        # Per-sample 9x9 confusion matrices in one GPU bincount
        idx = sample_offsets + 9 * label + pred
        cms = torch.bincount(idx[valid], minlength=bsz * 81).reshape(bsz, 9, 9).cpu().numpy()
        self.confusion += cms.sum(axis=0)
        for i, block in enumerate(block_ids):
            self.blocks[block] += cms[i]

        # Boundary counts on GPU
        self.boundaries += gpu_boundary_counts(pred, target_b, valid)

        # ECE bins on GPU (float64 confidence sum matching v72_metrics.Metrics)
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
    """Wraps ForTyV72Dataset to generate all 10 scenarios inside DataLoader workers."""

    def __init__(self, base_ds, norm: NormStats):
        self.base_ds = base_ds
        self.norm = norm

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> dict:
        item = self.base_ds[idx]
        sid = item["id"]
        x_ref = item["s2_clean_ref"]  # (4, 128, 128, 10) float32
        obs = item["obs_mask"]        # (4, 128, 128, 1) bool
        # Pre-flatten to (40, 128, 128) float32 matching forty_adapter.flatten_s2
        views = [np.ascontiguousarray(np.transpose(item["s2_clean"], (0, 3, 1, 2))).reshape(40, 128, 128)]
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
            "views": np.stack(views, axis=0),  # (10, 40, 128, 128) float32
        }


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def original_epoch(seed: int) -> int | None:
    path = SEED_DIRS[seed] / "train" / "CAC" / "run_summary.json"
    data = read_json(path)
    value = data.get("selected_last3_epoch")
    return int(value) if value is not None else None


def _pct(value):
    return None if value is None else float(value) * 100.0


def baseline_rows(seed: int) -> list[dict]:
    epoch = original_epoch(seed)
    summary = read_json(SEED_DIRS[seed] / "eval" / "CAC" / "eval_summary.json")
    if summary.get("split") != "validation" or summary.get("official_test_accessed") is not False:
        raise RuntimeError("Original 2B evaluation is not validation-only")
    scenes = summary["scenarios"]
    s0 = scenes["S0"]
    pooled = np.zeros((9, 9), dtype=np.int64)
    for scene in ("S1", "S2", "S3"):
        for cloud_seed in cloud.EVAL_CLOUD_SEEDS:
            pooled += np.asarray(scenes[f"{scene}:{cloud_seed}"]["confusion"], dtype=np.int64)
    pooled_scores = summarize(pooled)
    s0_f1 = [s0["classes"][name]["f1"] for name in ("natural", "planted", "tree_crops")]
    cloud_f1 = pooled_scores["f1"][:3]
    return [{
        "point_type": "2b_original_selected_epoch", "seed": seed, "epoch": epoch,
        "beta": "", "s0": s0["forest_macro_f1"] * 100.0,
        "s1": summary["forest_macro_f1_by_scene"]["S1"] * 100.0,
        "s2": summary["forest_macro_f1_by_scene"]["S2"] * 100.0,
        "s3": summary["forest_macro_f1_by_scene"]["S3"] * 100.0,
        "f_cloud": summary["F_cloud"] * 100.0,
        "s0_f1_natural": _pct(s0_f1[0]), "s0_f1_planted": _pct(s0_f1[1]), "s0_f1_tree_crops": _pct(s0_f1[2]),
        "fcloud_f1_natural": _pct(cloud_f1[0]), "fcloud_f1_planted": _pct(cloud_f1[1]),
        "fcloud_f1_tree_crops": _pct(cloud_f1[2]),
        "valid_pixels": int(s0["valid_pixels"]),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "source_eval_summary": str(SEED_DIRS[seed] / "eval" / "CAC" / "eval_summary.json"),
    }]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=WORK / "02_s0_scan" / "selection_2c0.json")
    parser.add_argument("--val-manifest", type=Path, default=INPUTS / "validation_manifest.csv")
    parser.add_argument("--norm-stats", type=Path, default=INPUTS / "norm_stats.json")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=16)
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

    selections = sorted(read_json(args.selection)["selections"], key=lambda r: (r["group"], r["seed"]))
    if len(selections) != 12:
        raise RuntimeError(f"Expected 12 selections, got {len(selections)}")

    weights_manifest = list(csv.DictReader((WORK / "00_stage" / "weights_manifest_2c0.csv").open(encoding="utf8")))

    # Load all 12 selected models onto GPU
    model_entries = []
    cac_entries = {}
    for row in selections:
        group, seed, epoch = row["group"], int(row["seed"]), int(row["selected_epoch"])
        ckpt_path = Path(row["checkpoint"])
        model, checkpoint = load_checkpoint(ckpt_path, norm.sha256, group=group)
        model.to(device).eval()
        meta_args = Args(val_manifest=args.val_manifest, norm_stats=args.norm_stats, checkpoint=ckpt_path)
        meta = eval_metadata(meta_args, checkpoint, "cloud_haze_v2")
        run_id = f"{group}_seed{seed}_epoch{epoch:02d}"
        entry = {
            "run_id": run_id, "group": group, "seed": seed, "epoch": epoch,
            "checkpoint_path": ckpt_path, "checkpoint_sha256": row["checkpoint_sha256"],
            "model": model, "meta": meta,
            "metrics": {key: FastMetricsGPU(device) for key in SCENARIOS},
        }
        model_entries.append(entry)
        if group == "CAC":
            # Prepare beta interpolation stats for U-CAC using the SAME epoch's untouched original checkpoint
            matches = [w for w in weights_manifest if w["group"] == "CAC"
                       and int(w["seed"]) == seed and int(w["epoch"]) == epoch]
            if len(matches) != 1:
                raise RuntimeError(f"Expected 1 original checkpoint for CAC/{seed}/ep{epoch}, got {len(matches)}")
            orig_state = torch.load(matches[0]["checkpoint"], map_location="cpu", weights_only=True)["state_dict"]
            clean_state = checkpoint["state_dict"]
            bns = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
            if len(bns) != 18:
                raise RuntimeError(f"Expected 18 BN layers for CAC/{seed}, got {len(bns)}")
            bn_stats = {
                name: (orig_state[f"{name}.running_mean"].to(device),
                       orig_state[f"{name}.running_var"].to(device),
                       clean_state[f"{name}.running_mean"].to(device),
                       clean_state[f"{name}.running_var"].to(device))
                for name, _ in bns
            }
            cac_entries[seed] = {"entry": entry, "bns": bns, "bn_stats": bn_stats}

    seeds = sorted(cac_entries)
    if seeds != [20261113, 20261114, 20261115]:
        raise RuntimeError(f"Missing U-CAC seeds: {seeds}")

    # Beta scan GPU confusion accumulators (for beta in 0.0, 0.25, 0.5, 0.75; beta=1.0 is identical to entry)
    beta_confusions = {
        (seed, beta, s_idx): torch.zeros(81, dtype=torch.int64, device=device)
        for seed in seeds for beta in BETAS[:-1] for s_idx in range(len(SCENARIOS))
    }

    def set_beta(seed: int, beta: float) -> None:
        info = cac_entries[seed]
        for name, module in info["bns"]:
            old_m, old_v, clean_m, clean_v = info["bn_stats"][name]
            if beta == 1.0:
                module.running_mean.copy_(clean_m)
                module.running_var.copy_(clean_v)
            else:
                module.running_mean.copy_((1.0 - beta) * old_m + beta * clean_m)
                module.running_var.copy_((1.0 - beta) * old_v + beta * clean_v)

    cloud_ds = CloudScenesDataset(base_dataset, norm)
    loader = DataLoader(cloud_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=False, prefetch_factor=1)

    print(f"[eval+beta-fast] 12 models + 3x4 U-CAC betas on {device}, "
          f"{expected} samples, batch_size={args.batch_size}, workers={args.workers}", flush=True)

    started = time.perf_counter()
    seen = 0
    verified_metrics = False
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            ids = batch["id"].tolist()
            block_ids = [blocks[sid] for sid in ids]
            label = batch["label_raw"].to(device, dtype=torch.int64)
            valid = batch["valid_mask"].to(device)
            bsz = label.shape[0]
            sample_offsets = (torch.arange(bsz, device=device, dtype=torch.int64) * 81)[:, None, None]
            target_b = gpu_boundary_labels(label, valid)
            label_valid_9 = 9 * label[valid]

            views = batch["views"]  # [B, 10, 40, 128, 128] CPU float32
            for s_idx, scen_key in enumerate(SCENARIOS):
                optical = views[:, s_idx].to(device, non_blocking=True)

                # 1) All 12 selected recalibrated models (for U-CAC, BN is at beta=1.0)
                for entry in model_entries:
                    logits = entry["model"](optical)
                    if not bool(torch.isfinite(logits).all()):
                        raise RuntimeError(f"Non-finite logits for {entry['run_id']} {scen_key}")
                    conf, idx_pred = logits.softmax(dim=1).max(dim=1)
                    pred = idx_pred + 1
                    entry["metrics"][scen_key].add_batch(
                        pred, conf, label, valid, target_b, block_ids, sample_offsets
                    )
                    # Self-test on batch 0, model 0, scenario 0 against stock v72_metrics.Metrics
                    if not verified_metrics:
                        ref = Metrics()
                        p_np, c_np = pred.cpu().numpy(), conf.cpu().numpy()
                        l_np, v_np = batch["label_raw"].numpy(), batch["valid_mask"].numpy()
                        for i in range(bsz):
                            ref.add(p_np[i], l_np[i], v_np[i], c_np[i], block_ids[i])
                        got = entry["metrics"][scen_key].to_stock_metrics()
                        assert np.array_equal(ref.confusion, got.confusion), "confusion mismatch!"
                        assert np.array_equal(ref.boundaries, got.boundaries), "boundaries mismatch!"
                        assert np.array_equal(ref.bin_count, got.bin_count), "bin_count mismatch!"
                        assert np.array_equal(ref.bin_correct, got.bin_correct), "bin_correct mismatch!"
                        assert np.allclose(ref.bin_confidence, got.bin_confidence, atol=1e-11, rtol=1e-11), "bin_conf mismatch!"
                        for bk, bcm in ref.blocks.items():
                            assert np.array_equal(bcm, got.blocks[bk]), f"block {bk} mismatch!"
                        verified_metrics = True
                        print("[eval+beta-fast] FastMetricsGPU exact-match self-test PASSED vs stock Metrics", flush=True)

                # 2) U-CAC beta scan for beta in {0.0, 0.25, 0.5, 0.75}, then restore beta=1.0
                for seed in seeds:
                    model = cac_entries[seed]["entry"]["model"]
                    for beta in BETAS[:-1]:
                        set_beta(seed, beta)
                        pred = model(optical).argmax(dim=1) + 1
                        beta_confusions[(seed, beta, s_idx)] += torch.bincount(
                            label_valid_9 + pred[valid], minlength=81
                        )
                    set_beta(seed, 1.0)

            seen += bsz
            if (batch_idx + 1) % 50 == 0 or seen == expected:
                el = time.perf_counter() - started
                rate = seen / max(el, 1e-6)
                eta = (expected - seen) / max(rate, 1e-6) / 60.0
                print(f"[eval+beta-fast] {seen}/{expected} ({el:.1f}s, {rate:.1f} tiles/s, ETA {eta:.1f} min)", flush=True)

    if seen != expected:
        raise RuntimeError(f"Scanned {seen} samples, expected {expected}")
    if file_sha256(args.val_manifest) != VAL_SHA256:
        raise RuntimeError("Validation manifest changed during evaluation")
    elapsed = time.perf_counter() - started
    print(f"[eval+beta-fast] finished all 12 eval_v72 + U-CAC beta scan in {elapsed:.1f}s", flush=True)

    # Write 12 eval_v72 output directories using stock write_evaluation
    for entry in model_entries:
        out_dir = WORK / "03_eval" / entry["run_id"]
        stock_results = {k: v.to_stock_metrics() for k, v in entry["metrics"].items()}
        means = write_evaluation(out_dir, entry["meta"], stock_results, samples=expected, elapsed=elapsed)
        print(f"[eval-out] {entry['run_id']}: S0={means['S0']:.4f} F_cloud={means['F_cloud']:.4f}", flush=True)

    # Write U-CAC beta scan outputs matching beta_scan_2c0.py schema
    out_beta = WORK / "05_beta"
    out_beta.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    rows = []
    for seed in seeds:
        cac_entry = cac_entries[seed]["entry"]
        for beta in BETAS:
            scene_scores = {}
            pooled = np.zeros((9, 9), dtype=np.int64)
            for s_idx, (scene, cloud_seed) in enumerate(SCENARIOS):
                key = scenario_key(scene, cloud_seed)
                if beta == 1.0:
                    cm = cac_entry["metrics"][(scene, cloud_seed)].confusion
                else:
                    cm = beta_confusions[(seed, beta, s_idx)].reshape(9, 9).cpu().numpy()
                scene_scores[key] = summarize(cm)
                if scene != "S0":
                    pooled += cm
            across = {
                scene: float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                      for s in cloud.EVAL_CLOUD_SEEDS]))
                for scene in ("S1", "S2", "S3")
            }
            f_cloud = float(np.mean([scene_scores[f"{scene}:{s}"]["forest_macro_f1"]
                                     for scene in ("S1", "S2", "S3") for s in cloud.EVAL_CLOUD_SEEDS]))
            s0 = scene_scores["S0"]
            pooled_scores = summarize(pooled)
            row = {
                "point_type": "beta_scan", "seed": seed,
                "epoch": cac_entry["epoch"], "beta": beta,
                "s0": s0["forest_macro_f1"] * 100.0,
                "s1": across["S1"] * 100.0, "s2": across["S2"] * 100.0, "s3": across["S3"] * 100.0,
                "f_cloud": f_cloud * 100.0,
                "s0_f1_natural": _pct(s0["f1"][0]), "s0_f1_planted": _pct(s0["f1"][1]),
                "s0_f1_tree_crops": _pct(s0["f1"][2]),
                "fcloud_f1_natural": _pct(pooled_scores["f1"][0]),
                "fcloud_f1_planted": _pct(pooled_scores["f1"][1]),
                "fcloud_f1_tree_crops": _pct(pooled_scores["f1"][2]),
                "valid_pixels": int(s0["valid_pixels"]),
                "checkpoint_sha256": cac_entry["checkpoint_sha256"],
                "source_eval_summary": "",
            }
            rows.append(row)
        per_seed[seed] = rows[-len(BETAS):]
    rows.extend(row for seed in seeds for row in baseline_rows(seed))

    fields = ("point_type", "seed", "epoch", "beta", "s0", "s1", "s2", "s3", "f_cloud",
              "s0_f1_natural", "s0_f1_planted", "s0_f1_tree_crops",
              "fcloud_f1_natural", "fcloud_f1_planted", "fcloud_f1_tree_crops",
              "valid_pixels", "checkpoint_sha256", "source_eval_summary")
    write_csv(out_beta / "ucac_beta_scan.csv", rows, fields)

    aggregate = {}
    for beta in BETAS:
        beta_rows = [r for r in rows if r["point_type"] == "beta_scan" and r["beta"] == beta]
        aggregate[str(beta)] = {
            "s0_mean": float(np.mean([r["s0"] for r in beta_rows])),
            "s0_sd": float(np.std([r["s0"] for r in beta_rows], ddof=1)),
            "f_cloud_mean": float(np.mean([r["f_cloud"] for r in beta_rows])),
            "f_cloud_sd": float(np.std([r["f_cloud"] for r in beta_rows], ddof=1)),
            "s0_f1_planted_mean": float(np.mean([r["s0_f1_planted"] for r in beta_rows])),
            "fcloud_f1_planted_mean": float(np.mean([r["fcloud_f1_planted"] for r in beta_rows])),
        }
    write_json(out_beta / "ucac_beta_scan.json", {
        "protocol": "step2c0_ucac_beta_scan_v1", "betas": list(BETAS),
        "val_manifest_sha256": VAL_SHA256, "samples": expected,
        "metric_units": "percent", "f_cloud": "mean of nine cloudy scenario forest macro F1",
        "per_seed": {str(seed): per_seed[seed] for seed in seeds},
        "aggregate": aggregate,
    })
    print(json.dumps({"eval_models": len(model_entries), "beta_aggregate": aggregate}), flush=True)


if __name__ == "__main__":
    main()
