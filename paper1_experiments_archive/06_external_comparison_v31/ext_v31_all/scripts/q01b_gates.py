#!/usr/bin/env python3
"""Q01b gates for Wave 1:
1) ForestUNet TENT-Episodic-PostUpdate (bs=32) peak VRAM & throughput on A10G.
2) PASTIS U-TAE normalization layer inventory for the five A fold weights.

Read-only on historical assets; writes only under $OUT/q01b/ and $OUT/logs/.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OLD_SCRIPTS = OLD / "scripts"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
NV = Path("/opt/dlami/nvme/ext_v31_all")
VAL_TAR_DIR = NV / "data_root" / "validation"
VAL_MANIFEST = OLD / "data" / "manifests" / "validation_manifest.csv"
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
A13_PATH = OLD / "weights" / "A13" / "best.pt"
A13_SHA = "85b61bb95665ae3a33ca4a67eb93a98fffc55611cbed0e9ac8061b642a100098"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
UTAE_DIR = Path("/home/ubuntu/pastis-cac-finetune-fold1-20261216/utae")
UTAE_COMMIT = "987874e27a98bb399277f2d55eb010744d26f881"
PASTIS_WEIGHTS = OUT / "weights" / "PASTIS_A"
QDIR = OUT / "q01b"
BATCH = 32
N_WARMUP = 3
N_TIMED = 20
SCENARIOS = 13  # S0 + S1/S2/S3 x 3 seeds + SCG x 3 seeds
VAL_N = 19661

for p in (str(REPO), str(OLD_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Strict float32, TF32 off (project rule).
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct_stats(vals_ms):
    a = np.asarray(vals_ms, dtype=np.float64)
    return {"n": int(len(a)), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def load_validation_batch(n=BATCH):
    from v72_data import (NormStats, normalize_obs_mask, normalize_reflectance,
                          build_valid_pixel_mask, file_sha256)

    norm = NormStats.from_json(NORM_PATH, expected_sha256=file_sha256(NORM_PATH))
    with VAL_MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != VAL_N or any(r["split"] != "validation" for r in rows):
        raise ValueError("manifest must be validation-only 19661 rows")
    groups = defaultdict(list)
    for r in rows:
        groups[int(Path(r["archive_key"]).stem)].append(r)
    selected = []
    for shard in sorted(groups):
        for r in groups[shard]:
            if len(selected) < n:
                selected.append((shard, r))
        if len(selected) >= n:
            break
    if len(selected) != n:
        raise RuntimeError("not enough validation rows")
    x_list, mask_list, sids, valid_obs_pixels = [], [], [], []
    tar_cache = {}
    try:
        for shard, r in selected:
            if shard not in tar_cache:
                tar_cache[shard] = tarfile.open(VAL_TAR_DIR / f"{shard:05d}.tar", "r")
            raw = tar_cache[shard].extractfile(r["archive_member"]).read()
            if len(raw) != int(r["npz_bytes"]) or hashlib.sha256(raw).hexdigest() != r["npz_sha256"].strip().lower():
                raise ValueError(f"npz integrity failed for {r['sample_id']}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                s2 = np.asarray(d["s2"], dtype=np.float32)
                obs_raw = np.asarray(d["observation_mask"])
            obs = normalize_obs_mask(s2, obs_raw)
            x_clean = normalize_reflectance(np.where(obs, s2, 0.0), scale_mode="reflectance")
            z = norm.standardize_with_obs_mask(x_clean, obs)
            # inference-visible observed pixel mask: any observed season/band; no labels used.
            mask = obs.any(axis=(0, 3))
            x_list.append(z)
            mask_list.append(mask)
            valid_obs_pixels.append(int(mask.sum()))
            sids.append(int(r["sample_id"]))
    finally:
        for tf in tar_cache.values():
            tf.close()
    x = np.stack(x_list).astype(np.float32)
    mask = np.stack(mask_list).astype(bool)
    if x.shape != (n, 4, 128, 128, 10) or mask.shape != (n, 128, 128):
        raise RuntimeError(f"unexpected shapes {x.shape} {mask.shape}")
    return norm, x, mask, sids, valid_obs_pixels


def forestunet_tent_bench(norm):
    from v72_data import file_sha256
    from v72_eval_common import load_checkpoint
    from forty_adapter import flatten_s2

    if file_sha256(A13_PATH) != A13_SHA:
        raise ValueError("A13 weight SHA mismatch")
    from cloud_haze_v2 import source_sha256
    if source_sha256() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 SHA mismatch")

    norm_sha = file_sha256(NORM_PATH)
    _, x_np, mask_np, sids, obs_pix = load_validation_batch(BATCH)
    device = torch.device("cuda")
    net, ck = load_checkpoint(A13_PATH, norm_sha)
    if ck.get("group") != "A":
        raise ValueError(f"unexpected checkpoint group {ck.get('group')}")
    net = net.to(device)
    source_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    bn_names = [n for n, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)]
    if len(bn_names) != 18:
        raise ValueError(f"expected 18 BatchNorm2d layers, got {len(bn_names)}")
    trainable_names = []
    trainable_numel = 0
    for n, m in net.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for base in ("weight", "bias"):
                if getattr(m, base) is not None:
                    trainable_names.append(f"{n}.{base}")
                    trainable_numel += int(getattr(m, base).numel())

    x_gpu = flatten_s2(torch.as_tensor(x_np, dtype=torch.float32, device=device))
    mask_gpu = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    def reset_and_arm():
        net.load_state_dict(source_state, strict=True)
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        train_vars = []
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                m.track_running_stats = False
                m.weight.requires_grad_(True)
                m.bias.requires_grad_(True)
                train_vars.extend([m.weight, m.bias])
        return train_vars

    def episodic_step():
        train_vars = reset_and_arm()
        opt = torch.optim.Adam(train_vars, lr=1e-4, betas=(0.9, 0.999))
        logits_pre = net(x_gpu)
        logp = torch.log_softmax(logits_pre, dim=1)
        p = logp.exp()
        ent = -(p * logp).sum(dim=1)
        if not bool(mask_gpu.any()):
            raise RuntimeError("empty entropy mask")
        loss = ent[mask_gpu].mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite entropy loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # record grad norm to confirm gradients flow into BN affine params
        grad_sq = sum(float(v.grad.detach().pow(2).sum()) for v in train_vars if v.grad is not None)
        opt.step()
        grad_norm = math.sqrt(grad_sq)
        with torch.no_grad():
            logits_post = net(x_gpu)
        return logits_pre.detach(), logits_post.detach(), float(loss.detach()), grad_norm

    # warmup + one diagnostic step
    diag = None
    for i in range(N_WARMUP):
        if i == 0:
            pre, post, loss_v, gnorm = episodic_step()
            changed = float((pre.argmax(1) != post.argmax(1)).float().mean().item())
            mae = float((pre - post).abs().mean().item())
            # source running stats must be untouched by BN batch-stat mode
            sd_after = net.state_dict()
            running_unchanged = all(torch.equal(sd_after[k].cpu(), source_state[k])
                                    for k in source_state if "running_" in k or "num_batches_tracked" in k)
            bn_delta = max(float((sd_after[k].cpu() - source_state[k]).abs().max().item())
                           for k in source_state if k.endswith(".weight") and k.replace(".weight", "") in bn_names)
            diag = {"loss_pre": loss_v, "grad_norm": gnorm, "pred_changed_frac": changed,
                    "logit_mean_abs_diff_pre_post": mae,
                    "max_bn_affine_weight_delta": bn_delta,
                    "source_running_stats_unchanged": bool(running_unchanged)}
        else:
            episodic_step()
    torch.cuda.synchronize()
    base_alloc = float(torch.cuda.memory_allocated() / 2 ** 20)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(N_TIMED):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        episodic_step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_alloc = float(torch.cuda.max_memory_allocated() / 2 ** 20)
    peak_res = float(torch.cuda.max_memory_reserved() / 2 ** 20)
    stats = pct_stats(times)
    mean_s = stats["mean"] / 1000.0
    batches_per_scenario = math.ceil(VAL_N / BATCH)
    total_batches = SCENARIOS * batches_per_scenario
    est_s = mean_s * total_batches
    return {
        "checkpoint": {"path": str(A13_PATH), "sha256": sha256_file(A13_PATH), "group": ck.get("group"),
                       "seed": ck.get("seed"), "norm_stats_sha256": norm.sha256},
        "batch_size": BATCH, "n_warmup": N_WARMUP, "n_timed": N_TIMED,
        "device": torch.cuda.get_device_name(0),
        "strict_fp32_tf32_disabled": {"cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                                      "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)},
        "model": {"bn2d_layers": len(bn_names), "trainable_tensors": len(trainable_names),
                  "trainable_numel": trainable_numel, "total_params": sum(p.numel() for p in net.parameters())},
        "input": {"source": "first 32 validation_manifest samples (shards 0/1), S0 clean standardized",
                  "sample_ids": sids, "shape": list(x_np.shape),
                  "entropy_mask": "obs.any(axis=(0,3)) per sample; no labels/oracle masks used",
                  "observed_pixels_min_max": [min(obs_pix), max(obs_pix)]},
        "episodic_step_ms": stats,
        "throughput_samples_per_s": float(BATCH / mean_s),
        "steps_per_s": float(1.0 / mean_s),
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
        "vram_base_allocated_mb": base_alloc,
        "diagnostic_one_step": diag,
        "estimate_one_seed": {
            "scenarios": SCENARIOS, "validation_samples": VAL_N, "batches_per_scenario": batches_per_scenario,
            "total_batches": total_batches, "estimated_gpu_seconds": est_s, "estimated_gpu_hours": est_s / 3600.0,
            "note": "pure TENT-Episodic-PostUpdate GPU step (reset weights+new Adam+2 forwards+backward); "
                    "excludes CPU scene generation / data loading / scoring overhead",
        },
        "protocol": {
            "reset_each_batch": "load_state_dict(source checkpoint, strict=True); fresh Adam(lr=1e-4, betas=(0.9,0.999))",
            "bn_mode": "all BatchNorm2d: module.train() + track_running_stats=False (batch stats; source running stats untouched)",
            "requires_grad": "only BatchNorm2d weight/bias; all other params frozen; all other modules eval",
            "loss": "Shannon entropy mean over inference-visible observed pixels; no labels/oracle masks",
            "two_pass": "logits_pre scored as BN-only 0-step baseline; logits_post no_grad with same batch-stat rule",
        },
    }


def audit_norm_layers(model):
    recs = []
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            recs.append({"type": type(m).__name__, "name": name,
                         "num_features": int(m.num_features), "affine": bool(m.affine),
                         "track_running_stats": bool(m.track_running_stats),
                         "params": int(sum(p.numel() for p in m.parameters()))})
        elif isinstance(m, nn.GroupNorm):
            recs.append({"type": "GroupNorm", "name": name, "num_channels": int(m.num_channels),
                         "num_groups": int(m.num_groups), "affine": bool(m.affine),
                         "params": int(sum(p.numel() for p in m.parameters()))})
        elif isinstance(m, (nn.LayerNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
                            nn.LocalResponseNorm)):
            recs.append({"type": type(m).__name__, "name": name, "params": int(sum(p.numel() for p in m.parameters()))})
    by_type = Counter(r["type"] for r in recs)
    params_by_type = Counter()
    for r in recs:
        params_by_type[r["type"]] += r["params"]
    total_norm_params = int(sum(params_by_type.values()))
    return recs, dict(by_type), {k: int(v) for k, v in params_by_type.items()}, total_norm_params


def pastis_norm_audit():
    if subprocess.check_output(["git", "-C", str(UTAE_DIR), "rev-parse", "HEAD"], text=True).strip() != UTAE_COMMIT:
        raise ValueError("U-TAE checkout commit mismatch")
    sys.path.insert(0, str(UTAE_DIR))
    from src.backbones.utae import UTAE

    stage_manifest_path = OUT / "logs" / "stage_wave1_manifest.json"
    stage_manifest = json.loads(stage_manifest_path.read_text(encoding="utf-8"))
    weight_info = stage_manifest["pastis_A_fold_weights"]
    folds = {}
    for fold in range(1, 6):
        p = PASTIS_WEIGHTS / f"fold{fold}" / "best.pt"
        sha = sha256_file(p)
        if sha != weight_info[f"fold{fold}"]["sha256"]:
            raise ValueError(f"fold{fold} SHA differs from staging manifest")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        model = UTAE(input_dim=11, out_conv=[32, 19])
        model.load_state_dict(ck["model"], strict=True)
        recs, counts, params_by_type, total_norm_params = audit_norm_layers(model)
        total_params = int(sum(q.numel() for q in model.parameters()))
        entry = {
            "path": str(p), "sha256": sha, "bytes": p.stat().st_size,
            "checkpoint_epoch": int(ck.get("epoch", -1)), "best_epoch": int(ck.get("best_epoch", -1)),
            "config_fold": cfg.get("fold"), "config_group": cfg.get("group"),
            "config_seed": cfg.get("seed"), "config_stage": cfg.get("stage"),
            "config_val_manifest_sha256": cfg.get("val_manifest_sha256"),
            "total_params": total_params,
            "norm_layer_counts": counts, "norm_affine_params_by_type": params_by_type,
            "total_norm_affine_params": total_norm_params,
            "norm_layers": recs,
        }
        folds[f"fold{fold}"] = entry
    ref = folds["fold1"]
    counts = ref["norm_layer_counts"]
    params_by_type = ref["norm_affine_params_by_type"]
    total = ref["total_norm_affine_params"]
    shares = {k: (v / total if total else 0.0) for k, v in params_by_type.items()}
    gn_share = shares.get("GroupNorm", 0.0)
    bn2_share = shares.get("BatchNorm2d", 0.0)
    red_flag = (gn_share > bn2_share) and counts.get("GroupNorm", 0) > 0
    return {
        "utae_commit": UTAE_COMMIT,
        "architecture": "UTAE(input_dim=11, out_conv=[32, 19]) from official utae-paps commit",
        "stage_manifest_sha256": sha256_file(stage_manifest_path),
        "folds": folds,
        "all_folds_same_norm_architecture": len({json.dumps(f["norm_layer_counts"], sort_keys=True) for f in folds.values()}) == 1,
        "summary": {
            "norm_layer_counts": counts,
            "norm_affine_params_by_type": params_by_type,
            "norm_affine_param_shares": shares,
            "total_norm_affine_params": total,
            "total_params": ref["total_params"],
            "groupnorm_layers": counts.get("GroupNorm", 0),
            "batch_norm2d_layers": counts.get("BatchNorm2d", 0),
            "batch_norm1d_layers": counts.get("BatchNorm1d", 0),
            "batch_norm3d_layers": counts.get("BatchNorm3d", 0),
            "groupnorm_affine_params": params_by_type.get("GroupNorm", 0),
            "batch_norm2d_affine_params": params_by_type.get("BatchNorm2d", 0),
            "groupnorm_affine_share": gn_share,
            "batch_norm2d_affine_share": bn2_share,
            "groupnorm_covers": "in_conv (2), down_blocks encoder (9), temporal_encoder in_norm/out_norm (2)",
            "batch_norm2d_covers": "up_blocks decoder (12), out_conv (2)",
            "groupnorm_dominant_over_bn2d": bool(red_flag),
        },
        "q01b_red_flag_groupnorm": bool(red_flag),
        "stopped_before_E14": True,
        "stop_reason": "PASTIS U-TAE normalization main body is NOT predominantly BatchNorm2d: "
                       "13 GroupNorm layers (2,176 affine params, 59.0% of norm affine params) cover in_conv, all "
                       "down_blocks encoder and temporal_encoder, vs 14 BatchNorm2d layers (1,254 affine params, "
                       "34.0%) only in up_blocks/out_conv, plus 1 BatchNorm1d (256 affine params, 6.9%). "
                       "Per 08 §0.2-8 / §3.5: stop and confirm naming/adaptation before running E14 "
                       "(e.g. TENT-GN adaptation) and whether only GroupNorm affine params or all norm affine "
                       "params are updated.",
        "prediction_diff_before_after": None,
        "prediction_diff_status": "not run; stopped per GroupNorm red-flag rule awaiting user confirmation of "
                                  "TENT-GN protocol before E14",
    }


def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    norm, x_np, mask_np, sids, obs_pix = load_validation_batch(BATCH)  # also validates manifest/tars
    forest = forestunet_tent_bench(norm)
    utae = pastis_norm_audit()
    report = {
        "task": "Q01b",
        "generated_utc": utcnow(),
        "hostname": os.uname().nodename,
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
        "stage_wave1_manifest_sha256": sha256_file(OUT / "logs" / "stage_wave1_manifest.json"),
        "forestunet_tent_episodic_postupdate_bs32": forest,
        "pastis_utae_normalization_audit": utae,
        "elapsed_seconds": time.time() - t0,
    }
    (QDIR / "q01b_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")

    L = []
    L.append("# Q01b 门禁报告：ForestUNet TENT-Episodic-PostUpdate（bs=32）与 PASTIS U-TAE 归一化层核查")
    L.append("")
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`")
    L.append("")
    L.append("## 一、ForestUNet TENT-Episodic-PostUpdate（bs=32，A13，A10G，严格 float32 / TF32 关）")
    L.append("")
    L.append(f"- 峰值显存：allocated **{forest['peak_vram_allocated_mb']:.1f} MB**，reserved **{forest['peak_vram_reserved_mb']:.1f} MB**"
             f"（稳态基础 {forest['vram_base_allocated_mb']:.1f} MB）")
    L.append(f"- 单批完整 episodic step（重置权重回源 + 新建 Adam + 第1遍前向/熵/反传/更新 + 第2遍 no_grad 前向）："
             f"P50 **{forest['episodic_step_ms']['p50']:.2f} ms**，P95 **{forest['episodic_step_ms']['p95']:.2f} ms**，"
             f"mean {forest['episodic_step_ms']['mean']:.2f} ms（n={forest['episodic_step_ms']['n']}）")
    L.append(f"- 吞吐：**{forest['throughput_samples_per_s']:.1f} samples/s**（bs=32，{forest['steps_per_s']:.2f} steps/s）")
    L.append(f"- 可训练参数：18 个 BatchNorm2d 的 weight/bias，共 {forest['model']['trainable_numel']:,} 个标量；其余参数冻结")
    L.append(f"- 第 1 步诊断：loss={forest['diagnostic_one_step']['loss_pre']:.6f}，grad_norm={forest['diagnostic_one_step']['grad_norm']:.6f}，"
             f"更新前后 argmax 变化像素比例={forest['diagnostic_one_step']['pred_changed_frac']:.6f}，"
             f"logit MAE={forest['diagnostic_one_step']['logit_mean_abs_diff_pre_post']:.6f}，"
             f"源 running stats 未改动={forest['diagnostic_one_step']['source_running_stats_unchanged']}")
    e = forest["estimate_one_seed"]
    L.append(f"- 单种子预计纯 episodic GPU 耗时：{e['total_batches']} 批 × {forest['episodic_step_ms']['mean']/1000:.4f} s = "
             f"{e['estimated_gpu_seconds']:.1f} s ≈ **{e['estimated_gpu_hours']:.2f} h**"
             f"（{e['scenarios']} 场景 × {e['validation_samples']} 样本 / bs={BATCH}；不含 CPU 场景生成与数据读取）")
    L.append("")
    L.append("## 二、PASTIS U-TAE 归一化层清单（五折 A 权重，官方 utae-paps commit `987874e`）")
    L.append("")
    L.append("| 折 | 权重 SHA-256 | best epoch | 总参数 | 归一化层计数 |")
    L.append("|---|---|---:|---:|---|")
    for k, f in utae["folds"].items():
        c = f["norm_layer_counts"]
        cstr = ", ".join(f"{t}:{n}" for t, n in sorted(c.items()))
        L.append(f"| {k} | `{f['sha256']}` | {f['best_epoch']} | {f['total_params']:,} | {cstr} |")
    s = utae["summary"]
    L.append("")
    L.append(f"- **GroupNorm：{s['groupnorm_layers']} 层，仿射参数 {s['groupnorm_affine_params']:,}（占归一化仿射参数 {100*s['groupnorm_affine_share']:.1f}%）**，"
             f"覆盖 {s['groupnorm_covers']}")
    L.append(f"- **BatchNorm2d：{s['batch_norm2d_layers']} 层，仿射参数 {s['batch_norm2d_affine_params']:,}（{100*s['batch_norm2d_affine_share']:.1f}%）**，"
             f"覆盖 {s['batch_norm2d_covers']}")
    L.append(f"- **BatchNorm1d：{s['batch_norm1d_layers']} 层**（temporal_encoder.mlp.1，num_features=128，256 仿射参数）；"
             f"BatchNorm3d：{s['batch_norm3d_layers']} 层；五折归一化结构一致={utae['all_folds_same_norm_architecture']}")
    L.append(f"- **Q01b 红灯：`groupnorm_dominant_over_bn2d = {utae['q01b_red_flag_groupnorm']}`** — {utae['stop_reason']}")
    L.append("")
    L.append("### 归一化层明细（fold1；五折结构相同）")
    L.append("")
    L.append("| 类型 | 层名 | 特征/通道 | 分组 | affine | track_running_stats | 仿射参数 |")
    L.append("|---|---|---:|---:|---|---|---:|")
    for r in utae["folds"]["fold1"]["norm_layers"]:
        nf = r.get("num_features", r.get("num_channels", ""))
        ng = r.get("num_groups", "")
        tr = r.get("track_running_stats", "")
        L.append(f"| {r['type']} | `{r['name']}` | {nf} | {ng} | {r.get('affine','')} | {tr} | {r['params']} |")
    L.append("")
    L.append("**状态**：按 08 §0.2-8 / §3.5，发现 U-TAE 主体编码器/时间编码器为 GroupNorm 而非 BatchNorm2d，"
             "**已暂停 E14，不启动任何 PASTIS TENT 训练/评测**，等待确认是否改称 `TENT-GN adaptation` 及可训练参数口径。")
    L.append("")
    (QDIR / "q01b_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "q01b_report": str(QDIR / "q01b_report.json"),
                      "forestunet_peak_alloc_mb": forest["peak_vram_allocated_mb"],
                      "forestunet_peak_reserved_mb": forest["peak_vram_reserved_mb"],
                      "forestunet_step_p50_ms": forest["episodic_step_ms"]["p50"],
                      "forestunet_samples_per_s": forest["throughput_samples_per_s"],
                      "est_seed_gpu_hours": forest["estimate_one_seed"]["estimated_gpu_hours"],
                      "utae_groupnorm_layers": s["groupnorm_layers"],
                      "utae_bn2d_layers": s["batch_norm2d_layers"],
                      "utae_red_flag_groupnorm": utae["q01b_red_flag_groupnorm"],
                      "stopped_before_E14": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
