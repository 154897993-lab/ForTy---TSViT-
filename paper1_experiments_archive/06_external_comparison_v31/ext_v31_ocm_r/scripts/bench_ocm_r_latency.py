#!/usr/bin/env python3
"""Step 2.3: Block C end-to-end efficiency / VRAM benchmark (same A10G, strict float32).

Pipelines compared (batch=1 P50/P95 latency over 100 tiles; batch=32 throughput):
  1. pure_A             : single A13 forward
  2. pure_CACstar       : single CAC*13 forward
  3. oracle_R_A         : truth mask M>=0.5 -> restore_cloudy_ref -> Z-score -> A13 forward
  4. ocm_R_A (E10)      : 4-season OCM detection -> mask class in {1,2} -> restore_cloudy_ref
                          -> Z-score -> A13 forward
  (+ optional for E11) oracle_R_CACstar, ocm_R_CACstar
Input tiles: first 100 validation tiles, S1 scene (seed 20261201, alpha 0.60, cov 0.40)
as the observed cloudy tile; truth mask from the scene's soft_mask >= 0.5.
Warmup: 20 single-tile iterations before latency timing; torch.cuda.synchronize() per sample.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1]
for _p in (str(OUT / "scripts"), str(OUT / "repo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ocm_v31_common as C  # noqa: E402
import q01d_ocm_audit as qa  # noqa: E402
from eval_ar_v72 import restore_cloudy_ref  # noqa: E402
from v72_data import NormStats, file_sha256  # noqa: E402
from v72_eval_common import infer, load_checkpoint  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402

NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
A_WEIGHT = ("weights/A13/best.pt",
            "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098")
CAC_WEIGHT = ("weights/CACstar13/epoch_5.pt",
              "178b0f9de2708bd98949b9c8153018b4b2278cdcdbdb969220e4c8adeb0d2e85")
N_TILES = 100
REPEATS_32 = 10
WARMUP = 20


def load_bench_tiles(n=100):
    """First n validation tiles: raw clean + S1 cloudy reflectance + truth mask."""
    rows = C.load_manifest()
    norm = NormStats.from_json(C.NORM_STATS, expected_sha256=NORM_SHA)
    groups = C.shard_groups(rows)
    tiles = []
    for sidx, grows in groups:
        if len(tiles) >= n:
            break
        tf = tarfile.open(C.val_tar_path(sidx), "r")
        for r in grows:
            if len(tiles) >= n:
                break
            raw = tf.extractfile(r["archive_member"]).read()
            d = C.parse_npz_bytes(raw, r, verify=True)
            sid = r["sid"]
            fused = C.eval_scenes_for_seed(d["x_clean"], sid, 20261201, d["obs"])
            x_cloud, soft = fused["S1"]
            truth = np.asarray(soft, dtype=np.float32) >= 0.5
            tiles.append({"sid": sid, "x_cloud": x_cloud.astype(np.float32),
                          "obs": d["obs"], "truth_mask": truth.astype(bool)})
        tf.close()
    if len(tiles) != n:
        raise RuntimeError(f"only {len(tiles)} tiles loaded")
    return tiles, norm


def ocm_params_m():
    try:
        from omnicloudmask.cloud_mask import collect_models
        models = collect_models(custom_models=None, inference_device=torch.device("cuda"),
                                inference_dtype=torch.float32, source="hugging_face",
                                destination_model_dir=str(qa.MODEL_DIR), model_version=None,
                                compile_models=False, patch_size=(128, 128), batch_size=16,
                                compile_mode="default")
        counts = [sum(p.numel() for p in m.parameters()) for m in models]
        return {"total_m": float(sum(counts) / 1e6),
                "per_model_m": [float(c / 1e6) for c in counts],
                "n_models": len(models)}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def pct_stats(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {"n": int(len(arr)), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "mean": float(arr.mean()),
            "min": float(arr.min()), "max": float(arr.max())}


@torch.inference_mode()
def main():
    tiles, norm = load_bench_tiles(N_TILES)
    device = torch.device("cuda")
    # load A13 and CAC*13
    wa, sa = A_WEIGHT
    wc, sc = CAC_WEIGHT
    if file_sha256(OUT / wa) != sa or file_sha256(OUT / wc) != sc:
        raise ValueError("benchmark weight sha mismatch")
    net_a, ck_a = load_checkpoint(OUT / wa, norm.sha256)
    net_c, ck_c = load_checkpoint(OUT / wc, norm.sha256)
    net_a = net_a.to(device)
    net_c = net_c.to(device)
    params_a_m = float(sum(p.numel() for p in net_a.parameters()) / 1e6)
    params_c_m = float(sum(p.numel() for p in net_c.parameters()) / 1e6)
    torch.cuda.synchronize()

    # precompute pure-forward GPU inputs (observed cloudy tile standardized)
    z_obs = [norm.standardize_with_obs_mask(t["x_cloud"], t["obs"]) for t in tiles]
    x_a_100 = flatten_s2(torch.as_tensor(np.stack(z_obs)[:N_TILES])).to(device)  # [100,40,128,128]
    del z_obs

    def oracle_prep(tile):
        restored = restore_cloudy_ref(tile["x_cloud"], tile["truth_mask"], tile["obs"])
        return norm.standardize_with_obs_mask(restored, tile["obs"])

    def ocm_prep(tile):
        inp = qa.build_ocm_input(tile["x_cloud"], tile["obs"])       # (4,3,H,W)
        cls = qa.ocm_predict(inp, batch_size=16)                     # (4,H,W)
        mask = np.isin(cls, (1, 2))
        restored = restore_cloudy_ref(tile["x_cloud"], mask, tile["obs"])
        return norm.standardize_with_obs_mask(restored, tile["obs"])

    # ---------- single-tile latency (batch=1), warmup 20 + 100 timed tiles ----------
    def measure_latency(fn):
        for i in range(WARMUP):
            fn(i)
        torch.cuda.synchronize()
        times = []
        for i in range(N_TILES):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(i)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return pct_stats(times)

    def pure_a_1(i):
        net_a(x_a_100[i:i + 1])

    def pure_c_1(i):
        net_c(x_a_100[i:i + 1])

    def oracle_a_1(i):
        z = oracle_prep(tiles[i])
        infer(net_a, z[None], device)

    def oracle_c_1(i):
        z = oracle_prep(tiles[i])
        infer(net_c, z[None], device)

    def ocm_a_1(i):
        z = ocm_prep(tiles[i])
        infer(net_a, z[None], device)

    def ocm_c_1(i):
        z = ocm_prep(tiles[i])
        infer(net_c, z[None], device)

    lat = {}
    lat["pure_A"] = measure_latency(pure_a_1)
    lat["pure_CACstar"] = measure_latency(pure_c_1)
    x_a_32 = x_a_100[:32].clone()
    del x_a_100
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    vram_base_mb = float(torch.cuda.memory_allocated() / 2 ** 20)
    lat["oracle_R_A"] = measure_latency(oracle_a_1)
    lat["ocm_R_A"] = measure_latency(ocm_a_1)
    lat["oracle_R_CACstar"] = measure_latency(oracle_c_1)
    lat["ocm_R_CACstar"] = measure_latency(ocm_c_1)
    for k, v in lat.items():
        print(f"[bench] latency {k}: p50={v['p50']:.2f} ms p95={v['p95']:.2f} ms", flush=True)

    # ---------- batch=32 throughput ----------
    def peak_reset():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    def vram():
        return {"peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
                "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20)}

    def throughput(fn32):
        for _ in range(3):
            fn32()
        torch.cuda.synchronize()
        peak_reset()
        t0 = time.perf_counter()
        for _ in range(REPEATS_32):
            fn32()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return 32.0 * REPEATS_32 / dt, dt, vram()

    def pure_a_32():
        net_a(x_a_32)

    def pure_c_32():
        net_c(x_a_32)

    def oracle_a_32():
        z = np.stack([oracle_prep(tiles[i]) for i in range(32)])
        infer(net_a, z, device)

    def oracle_c_32():
        z = np.stack([oracle_prep(tiles[i]) for i in range(32)])
        infer(net_c, z, device)

    def ocm_a_32():
        frames = np.concatenate([qa.build_ocm_input(tiles[i]["x_cloud"], tiles[i]["obs"])
                                 for i in range(32)], axis=0)     # (128,3,H,W)
        cls = qa.ocm_predict(frames, batch_size=16)             # (128,H,W)
        zs = []
        for i in range(32):
            c = cls[i * 4:(i + 1) * 4]
            mask = np.isin(c, (1, 2))
            restored = restore_cloudy_ref(tiles[i]["x_cloud"], mask, tiles[i]["obs"])
            zs.append(norm.standardize_with_obs_mask(restored, tiles[i]["obs"]))
        infer(net_a, np.stack(zs), device)

    def ocm_c_32():
        frames = np.concatenate([qa.build_ocm_input(tiles[i]["x_cloud"], tiles[i]["obs"])
                                 for i in range(32)], axis=0)
        cls = qa.ocm_predict(frames, batch_size=16)
        zs = []
        for i in range(32):
            c = cls[i * 4:(i + 1) * 4]
            mask = np.isin(c, (1, 2))
            restored = restore_cloudy_ref(tiles[i]["x_cloud"], mask, tiles[i]["obs"])
            zs.append(norm.standardize_with_obs_mask(restored, tiles[i]["obs"]))
        infer(net_c, np.stack(zs), device)

    thr = {}
    for name, fn in (("pure_A", pure_a_32), ("pure_CACstar", pure_c_32),
                     ("oracle_R_A", oracle_a_32), ("ocm_R_A", ocm_a_32),
                     ("oracle_R_CACstar", oracle_c_32), ("ocm_R_CACstar", ocm_c_32)):
        tps, dt, vr = throughput(fn)
        thr[name] = {"tiles_per_s": float(tps), "elapsed_s_for_32tiles": float(dt), **vr}
        print(f"[bench] throughput {name}: {tps:.1f} tiles/s ({dt:.2f}s / 32 tiles)", flush=True)

    ocm_par = ocm_params_m()
    pipelines = {}
    meta_map = {
        "pure_A": ("A13 single forward (input standardized observed-cloudy tile already on GPU)", 1),
        "pure_CACstar": ("CAC*13 single forward (input standardized observed-cloudy tile already on GPU)", 1),
        "oracle_R_A": ("truth mask M>=0.5 -> restore_cloudy_ref -> Z-score -> A13 forward (includes H2D copy in infer)", 1),
        "ocm_R_A": ("4-season OCM detection (2 model ensemble) -> class in {1,2} mask -> restore_cloudy_ref -> Z-score -> A13 forward", 5),
        "oracle_R_CACstar": ("truth mask M>=0.5 -> restore_cloudy_ref -> Z-score -> CAC*13 forward", 1),
        "ocm_R_CACstar": ("4-season OCM detection -> class in {1,2} mask -> restore_cloudy_ref -> Z-score -> CAC*13 forward", 5),
    }
    params = {"pure_A": params_a_m, "pure_CACstar": params_c_m,
              "oracle_R_A": params_a_m, "ocm_R_A": params_a_m,
              "oracle_R_CACstar": params_c_m, "ocm_R_CACstar": params_c_m}
    for name, (desc, fwd) in meta_map.items():
        pipelines[name] = {
            "description": desc,
            "params_m": params[name] + (ocm_par.get("total_m", 0.0) if name.startswith("ocm_") else 0.0),
            "segmentation_params_m": params[name],
            "ocm_params_m": ocm_par.get("total_m") if name.startswith("ocm_") else None,
            "forward_calls_per_tile": fwd,
            "neural_model_forward_passes_per_tile": (9 if name.startswith("ocm_") else 1),
            "latency_batch1_ms": lat[name],
            "throughput_batch32_tiles_per_s": thr[name]["tiles_per_s"],
            "batch32_elapsed_s_for_32tiles": thr[name]["elapsed_s_for_32tiles"],
            "peak_vram_allocated_mb": thr[name]["peak_vram_allocated_mb"],
            "peak_vram_reserved_mb": thr[name]["peak_vram_reserved_mb"],
        }
    result = {
        "meta": {
            "task": "Block C end-to-end efficiency & VRAM benchmark (E10/E11 OCM-R)",
            "generated_utc": C.utcnow(), "split": "validation", "official_test_accessed": False,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_mb": torch.cuda.get_device_properties(0).total_memory / 2 ** 20,
            "torch_version": torch.__version__, "inference_dtype": "float32",
            "strict_fp32_tf32_disabled": True,
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "warmup_iterations": WARMUP, "n_latency_tiles": N_TILES,
            "throughput_batch_size": 32, "throughput_repeats": REPEATS_32,
            "tile_source": "first 100 validation_manifest tiles; S1 scene eval_seed=20261201 "
                           "alpha_op=0.60 target_coverage=0.40 as observed cloudy tile; "
                           "oracle truth mask = scene soft_mask >= 0.5",
            "params": {"A13_m": params_a_m, "CACstar13_m": params_c_m, "OCM": ocm_par},
            "vram_base_allocated_mb": vram_base_mb,
            "notes": [
                "Latency batch=1: torch.cuda.synchronize() before/after every timed tile; P50/P95 over 100 tiles.",
                "Pure A / pure CAC* forward inputs are precomputed standardized tensors resident on GPU "
                "(their GPU memory is included in peak_vram_allocated_mb for those rows).",
                "Oracle-R+A and OCM-R+A rows include numpy restoration, Z-score, flatten and H2D copy inside timing.",
                "forward_calls_per_tile counts 4 season OCM detection calls + 1 segmentation call = 5 for OCM-R; "
                "each OCM call runs the 2-model ensemble (neural_model_forward_passes_per_tile = 4*2+1 = 9).",
            ],
        },
        "pipelines": pipelines,
    }
    (OUT / "latency_benchmark.json").write_text(
        json.dumps(qa.to_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({"ok": True, "latency_benchmark": str(OUT / "latency_benchmark.json")}))


if __name__ == "__main__":
    main()
