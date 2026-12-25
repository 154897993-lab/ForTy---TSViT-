#!/usr/bin/env python3
"""Q01e Block C efficiency/VRAM/FLOPs benchmark for new external methods on A10G.

Measures (same protocol as E10/E11 Block C: warmup 20 + 100 tiles for batch=1 latency,
batch=32 throughput over 10 repeats, torch.cuda.synchronize around timing):
  - ForestUNet reference (A13 best.pt; identical inference graph for Cloud-JSD E03,
    MT-sup E04, DualSup / DualSup-Matched E05/E06, and A)
  - ForestUNetDualBN (E01 seed13 best.pt, fixed clean_bn branch, single forward)
  - TSViTSeasonDense patch=8 (E07 epoch_23.pt; identical graph for E08/E09), BF16 autocast
  - TENT-Episodic-PostUpdate from Q01b measured on the same A10G (reused, no rerun)
  - E10/E11 rows reused from OLD/latency_benchmark.json
  - U-TILISE-10B + A (E12) marked blocked (no A_20k seed13 weights / E12 not run)

FLOPs: torch.utils.flop_counter.FlopCounterMode, one forward, batch=1 (device-independent).
Tiles: first 100 validation_manifest tiles, S1 cloud scene (seed 20261201, alpha 0.60,
coverage 0.40), standardized; same input construction as E10/E11 benchmark.
Fixed-BN-branch main inference; strict float32 for ForestUNet-family, BF16 for TSViT.
"""
from __future__ import annotations

import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import tarfile

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OLD_SCRIPTS = OLD / "scripts"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
QDIR = OUT / "Q01e"
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
A13_WEIGHT = OLD / "weights" / "A13" / "best.pt"
A13_SHA = "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098"
E01_WEIGHT = OUT / "E01" / "seed13" / "best.pt"
E01_SHA = "afb5167d53af2b36fad7e79f5108a41460de5a78757d0a97e682f73b771ce2c1"
E07_CKPT = OUT / "E07" / "checkpoints" / "epoch_23.pt"
E07_SHA = "2d6e7fe442adfe8ad422f4d56be22238f934be74eeb6e8d989e7b90fdb5dbf6d"
OFFICIAL_COMMIT = "53e655936be088522ec419b3ead38684c20ae1ec"
N_TILES = 100
WARMUP = 20
REPEATS_32 = 10
BATCH32 = 32

for p in (str(REPO), str(OLD_SCRIPTS), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def pct_stats(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {"n": int(len(arr)), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "mean": float(arr.mean()),
            "min": float(arr.min()), "max": float(arr.max())}


def load_tiles(n=N_TILES):
    import ocm_v31_common as C
    from v72_data import NormStats
    rows = C.load_manifest()
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    groups = C.shard_groups(rows)
    zs = []
    for sidx, grows in groups:
        if len(zs) >= n:
            break
        tf = tarfile.open(DATA_ROOT / "validation" / f"{int(sidx):05d}.tar", "r")
        for r in grows:
            if len(zs) >= n:
                break
            raw = tf.extractfile(r["archive_member"]).read()
            d = C.parse_npz_bytes(raw, r, verify=True)
            fused = C.eval_scenes_for_seed(d["x_clean"], r["sid"], 20261201, d["obs"])
            x_cloud = fused["S1"][0]
            z = norm.standardize_with_obs_mask(x_cloud, d["obs"])
            zs.append(np.asarray(z, dtype=np.float32))
        tf.close()
    if len(zs) != n:
        raise RuntimeError(f"loaded {len(zs)} tiles != {n}")
    return zs, norm


def flops_count():
    """Return GFLOPs for one forward at batch=1 on CPU (architecture invariant)."""
    from torch.utils.flop_counter import FlopCounterMode
    from forest_unet import ForestUNet
    from dualbn_model import ForestUNetDualBN
    from tsvit_adapter import TSViTSeasonDense
    out = {}
    m = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.randn(1, 40, 128, 128))
    out["forestunet"] = float(fc.get_total_flops() / 1e9)
    m = ForestUNetDualBN(in_channels=40, num_classes=8, base_channels=16).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.randn(1, 40, 128, 128), "clean")
    out["dualbns_clean"] = float(fc.get_total_flops() / 1e9)
    m = TSViTSeasonDense(patch_size=8, img_res=128, num_classes=8, num_frames=4,
                         num_channels=10, dim=128, temporal_depth=4, spatial_depth=4,
                         heads=4, dim_head=32, mlp_dim=256, dropout=0.1, emb_dropout=0.1,
                         pool="cls").eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.randn(1, 4, 10, 128, 128))
    out["tsvit_patch8"] = float(fc.get_total_flops() / 1e9)
    return out


@torch.inference_mode()
def measure(name, model, x_full_factory, forward_fn, bf16=False):
    """Latency (warmup 20 + 100 tiles, sync per tile) + batch32 throughput + peak VRAM.
    The 100-tile latency buffer is released before batch32 timing/peak-VRAM, matching
    the E10/E11 benchmark protocol (only the batch32 input tensor stays resident)."""
    device = torch.device("cuda")
    model = model.to(device).eval()
    x_full = x_full_factory()
    x32 = x_full[:BATCH32].clone()
    x1 = [x_full[i:i + 1] for i in range(N_TILES)]

    def call(x):
        if bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return forward_fn(model, x)
        return forward_fn(model, x)

    with torch.no_grad():
        for i in range(WARMUP):
            call(x1[i % N_TILES])
        torch.cuda.synchronize()
        times = []
        for i in range(N_TILES):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            call(x1[i])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        lat = pct_stats(times)
        # release 100-tile latency buffer before throughput / peak VRAM
        x1 = None
        del x_full
        gc.collect()
        torch.cuda.empty_cache()
        for _ in range(3):
            call(x32)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPEATS_32):
            call(x32)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = float((BATCH32 * REPEATS_32) / dt)
        peak_alloc = float(torch.cuda.max_memory_allocated() / 2 ** 20)
        peak_res = float(torch.cuda.max_memory_reserved() / 2 ** 20)
    print(f"[q01e bench] {name}: P50={lat['p50']:.2f}ms P95={lat['p95']:.2f}ms "
          f"batch32={tps:.1f} tiles/s peak={peak_alloc:.1f}/{peak_res:.1f}MB", flush=True)
    return {
        "latency_batch1_ms": lat,
        "throughput_batch32_tiles_per_s": tps,
        "batch32_elapsed_s_for_32tiles": float(dt / REPEATS_32),
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
    }


def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    if sha256_file(A13_WEIGHT) != A13_SHA:
        raise ValueError("A13 weight sha mismatch")
    if sha256_file(E01_WEIGHT) != E01_SHA:
        raise ValueError("E01 weight sha mismatch")
    if sha256_file(E07_CKPT) != E07_SHA:
        raise ValueError("E07 epoch_23 sha mismatch")
    t_start = time.time()
    zs, norm = load_tiles(N_TILES)
    flops = flops_count()
    print(f"[q01e bench] flops: {flops}", flush=True)
    device = torch.device("cuda")
    pipelines = {}

    # ---------- ForestUNet reference (A13) ----------
    from v72_eval_common import load_checkpoint
    from forty_adapter import flatten_s2
    from forest_unet import ForestUNet

    net_a, _ = load_checkpoint(A13_WEIGHT, norm.sha256)
    res = measure("forestunet_ref", net_a,
                  lambda: flatten_s2(torch.as_tensor(np.stack(zs))).to(device),
                  lambda m, x: m(x))
    pipelines["forestunet (A/DualSup/DualSup-Matched/Cloud-JSD/MT-sup ref)"] = {
        "model": "ForestUNet", "params": int(sum(p.numel() for p in net_a.parameters())),
        "params_m": float(sum(p.numel() for p in net_a.parameters()) / 1e6),
        "flops_g": flops["forestunet"], "forward_calls_per_tile": 1,
        "weight": str(A13_WEIGHT), "weight_sha256": A13_SHA,
        "precision": "float32", **res,
    }
    del net_a
    gc.collect(); torch.cuda.empty_cache()

    # ---------- ForestUNetDualBN (E01 best, clean_bn fixed main inference) ----------
    from dualbn_model import ForestUNetDualBN
    ck = torch.load(E01_WEIGHT, map_location="cpu", weights_only=True)
    net_d = ForestUNetDualBN(in_channels=40, num_classes=8, base_channels=16)
    net_d.load_state_dict(ck["state_dict"], strict=True)
    res = measure("dualbns_clean", net_d,
                  lambda: flatten_s2(torch.as_tensor(np.stack(zs))).to(device),
                  lambda m, x: m(x, "clean"))
    pipelines["ForestUNetDualBN (Cloud Dual-BN E01/E02, clean_bn main)"] = {
        "model": "ForestUNetDualBN", "params": int(sum(p.numel() for p in net_d.parameters())),
        "params_m": float(sum(p.numel() for p in net_d.parameters()) / 1e6),
        "flops_g": flops["dualbns_clean"], "forward_calls_per_tile": 1,
        "weight": str(E01_WEIGHT), "weight_sha256": E01_SHA,
        "precision": "float32", "fixed_bn_branch": "clean_bn", **res,
    }
    del net_d, ck
    gc.collect(); torch.cuda.empty_cache()

    # ---------- TSViTSeasonDense patch=8 BF16 (E07/E08/E09 graph) ----------
    from tsvit_adapter import TSViTSeasonDense, official_commit
    if official_commit() != OFFICIAL_COMMIT:
        raise ValueError("official commit mismatch")
    ck = torch.load(E07_CKPT, map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    net_t = TSViTSeasonDense(patch_size=8, img_res=128, num_classes=8, num_frames=4,
                             num_channels=10, dim=128, temporal_depth=4, spatial_depth=4,
                             heads=4, dim_head=32, mlp_dim=256, dropout=0.1, emb_dropout=0.1,
                             pool="cls")
    net_t.load_state_dict(ck["state_dict"], strict=True)
    z_np = np.stack(zs).astype(np.float32)  # [100,4,128,128,10]
    res = measure("tsvit_patch8_bf16", net_t,
                  lambda: torch.as_tensor(z_np).to(device).permute(0, 1, 4, 2, 3).contiguous(),
                  lambda m, x: m(x), bf16=True)
    pipelines["TSViTSeasonDense (TSViT-A/DualSup/CAC-LN, patch=8 BF16)"] = {
        "model": "TSViTSeasonDense", "params": int(sum(p.numel() for p in net_t.parameters())),
        "params_m": float(sum(p.numel() for p in net_t.parameters()) / 1e6),
        "flops_g": flops["tsvit_patch8"], "forward_calls_per_tile": 1,
        "weight": str(E07_CKPT), "weight_sha256": E07_SHA,
        "precision": "bfloat16 autocast", "official_commit": OFFICIAL_COMMIT, **res,
    }
    del net_t, zs, z_np, ck
    gc.collect(); torch.cuda.empty_cache()

    # ---------- E10/E11 existing rows (same A10G, reused) ----------
    e10 = json.loads((OLD / "latency_benchmark.json").read_text(encoding="utf-8"))
    e10_map = {
        "pure_A": "pure_A (E10/E11 benchmark)",
        "pure_CACstar": "pure_CACstar (E10/E11 benchmark)",
        "oracle_R_A": "oracle_R_A (E10/E11 benchmark)",
        "ocm_R_A": "ocm_R_A (E10)",
        "oracle_R_CACstar": "oracle_R_CACstar (E10/E11 benchmark)",
        "ocm_R_CACstar": "ocm_R_CACstar (E11)",
    }
    for k, label in e10_map.items():
        p = e10["pipelines"][k]
        row = {
            "model": k, "params_m": float(p["params_m"]),
            "params": None,
            "flops_g": flops["forestunet"] if k != "ocm_R_A" and k != "ocm_R_CACstar" else None,
            "forward_calls_per_tile": int(p["forward_calls_per_tile"]),
            "neural_model_forward_passes_per_tile": int(p.get("neural_model_forward_passes_per_tile", p["forward_calls_per_tile"])),
            "description": p.get("description"),
            "latency_batch1_ms": p["latency_batch1_ms"],
            "throughput_batch32_tiles_per_s": float(p["throughput_batch32_tiles_per_s"]),
            "batch32_elapsed_s_for_32tiles": float(p["batch32_elapsed_s_for_32tiles"]),
            "peak_vram_allocated_mb": float(p["peak_vram_allocated_mb"]),
            "peak_vram_reserved_mb": float(p["peak_vram_reserved_mb"]),
            "source": "E10/E11 latency_benchmark.json (reused)",
        }
        pipelines[label] = row

    # ---------- TENT-PostUpdate from Q01b (same A10G) ----------
    q01b = json.loads((OUT / "q01b" / "q01b_report.json").read_text(encoding="utf-8"))
    t = q01b["forestunet_tent_episodic_postupdate_bs32"]
    pipelines["TENT-Episodic-PostUpdate (E13, bs=32)"] = {
        "model": "ForestUNet + episodic BN affine TENT", "params": int(t["model"]["total_params"]),
        "params_m": float(t["model"]["total_params"] / 1e6),
        "flops_g": float(2.0 * flops["forestunet"]),
        "flops_note": "2 forward passes per tile (1 grad pass + 1 no_grad pass); backward not counted",
        "forward_calls_per_tile": 2,
        "batch1_latency_applicable": False,
        "batch1_latency_note": "not applicable: TENT-Episodic-PostUpdate requires bs=32 batch-stat BN; Q01b measured bs=32 only",
        "batch32_step_p50_ms": float(t["episodic_step_ms"]["p50"]),
        "batch32_step_p95_ms": float(t["episodic_step_ms"]["p95"]),
        "per_tile_equivalent_p50_ms": float(t["episodic_step_ms"]["p50"] / 32.0),
        "throughput_batch32_tiles_per_s": float(t["throughput_samples_per_s"]),
        "peak_vram_allocated_mb": float(t["peak_vram_allocated_mb"]),
        "peak_vram_reserved_mb": float(t["peak_vram_reserved_mb"]),
        "source": "Q01b q01b_report.json (same A10G, reused)",
    }
    # ---------- U-TILISE-10B + A blocked ----------
    pipelines["U-TILISE-10B + A (E12)"] = {
        "model": "U-TILISE-10B + A_20k", "status": "BLOCKED_MISSING_ASSETS",
        "params": None, "params_m": None, "flops_g": None, "forward_calls_per_tile": None,
        "note": "E12 not run: A_20k seed13 best.pt missing (checked S3/local/historical); "
                "U-TILISE-10B adaptation/training not executed. No efficiency numbers fabricated.",
    }

    result = {
        "meta": {
            "task": "Q01e Block C efficiency benchmark (new external methods; A10G)",
            "generated_utc": utcnow(), "hostname": __import__("os").uname().nodename,
            "split": "validation", "official_test_accessed": False,
            "test_20148_accessed": False, "pastis_test_accessed": False,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_mb": float(torch.cuda.get_device_properties(0).total_memory / 2 ** 20),
            "torch_version": torch.__version__,
            "warmup_iterations": WARMUP, "n_latency_tiles": N_TILES,
            "throughput_batch_size": BATCH32, "throughput_repeats": REPEATS_32,
            "latency_protocol": "batch=1 forward on precomputed GPU tile; torch.cuda.synchronize() before/after every tile; P50/P95 over 100 tiles",
            "throughput_protocol": "batch=32 forward x10 after 3 warmups; 100-tile latency buffer released before throughput/peak VRAM; peak VRAM measured after reset_peak_memory_stats; batch32 input tensor resident on GPU counted (same protocol as E10/E11 benchmark)",
            "tile_source": "first 100 validation_manifest tiles; S1 scene eval_seed=20261201 alpha_op=0.60 target_coverage=0.40; standardized reflectance; same construction as E10/E11 benchmark",
            "flops_method": "torch.utils.flop_counter.FlopCounterMode, batch=1 single forward (device-independent); GFLOPs; backward not counted",
            "precision": "float32 (ForestUNet / ForestUNetDualBN; TF32 disabled); bfloat16 autocast (TSViTSeasonDense patch=8 per Q01e spec)",
            "strict_fp32_tf32_disabled": True,
            "weights": {"A13": A13_SHA, "E01_best": E01_SHA, "E07_epoch23": E07_SHA},
            "flops_raw_g": flops,
            "notes": [
                "Cloud-JSD (E03) and MT-sup (E04) use the identical ForestUNet inference graph (single forward, shared BN); no E03/E04 checkpoints are stored on server A (they remain on shut-down B/C NVMe). Their efficiency equals the ForestUNet reference row; no separate weights are required for architecture latency/FLOPs.",
                "DualSup / DualSup-Matched (E05/E06) inference is also identical ForestUNet single forward; same reference row.",
                "TSViT-A / TSViT-DualSup / TSViT-CAC-LN share the identical TSViTSeasonDense patch=8 inference graph; measured with E07 epoch_23 weight, BF16 autocast per instruction.",
                "TENT row reused from Q01b measured on the same A10G and same model class; TENT has 2 forward passes (grad pass + no_grad pass) per tile and no meaningful batch=1 mode.",
                "U-TILISE-10B + A (E12) blocked: A_20k seed13 best.pt missing and E12 training/eval not run; field left null.",
            ],
        },
        "pipelines": pipelines,
    }
    (QDIR / "q01e_efficiency_benchmark.json").write_text(
        json.dumps(to_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # CSV table
    rows = []
    for name, p in pipelines.items():
        lat = p.get("latency_batch1_ms") or {}
        rows.append({
            "pipeline": name,
            "status": p.get("status", "measured"),
            "params_m": p.get("params_m"),
            "flops_g": p.get("flops_g"),
            "forward_calls_per_tile": p.get("forward_calls_per_tile"),
            "latency_batch1_p50_ms": lat.get("p50"),
            "latency_batch1_p95_ms": lat.get("p95"),
            "batch32_step_p50_ms": p.get("batch32_step_p50_ms"),
            "throughput_batch32_tiles_per_s": p.get("throughput_batch32_tiles_per_s"),
            "peak_vram_allocated_mb": p.get("peak_vram_allocated_mb"),
            "peak_vram_reserved_mb": p.get("peak_vram_reserved_mb"),
            "precision": p.get("precision", ""),
            "source": p.get("source", "Q01e measured on A10G"),
        })
    fields = list(rows[0].keys())
    with (QDIR / "q01e_block_c_efficiency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Q01E_BENCH_DONE elapsed={time.time() - t_start:.1f}s -> {QDIR}", flush=True)


if __name__ == "__main__":
    main()
