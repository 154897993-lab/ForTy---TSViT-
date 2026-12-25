#!/usr/bin/env python3
"""Q01a gates: TSViT dual-view patch=4 vs patch=8 200-step throughput gate
(preheat 50 optimizer steps, then timed 200; real DataLoader included) and
ForestUNetDualBN 200-step smoke (strict float32).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
DATA_ROOT = Path("/opt/dlami/nvme/ext_v31_all/data_root")
MANIFEST_20K = OLD / "data" / "manifests" / "train_20k.csv"
NORM_PATH = OLD / "data" / "manifests" / "norm_stats.json"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"
CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
TRAIN20K_SHA = "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229"
QDIR = OUT / "Q01a"
SEED = 20261113

for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def reset_host_peak():
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
    except Exception:
        pass


def host_peak_gb():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return {"vmhwm_gb": kb / (1024 ** 2)}
    except Exception:
        pass
    import resource
    return {"ru_maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)}


def make_dataset(mode, epoch=1):
    from v72_data import NormStats, file_sha256
    from v72_eval_common import require_frozen_cloud
    from cloud_haze_v2 import source_sha256
    if require_frozen_cloud() != CLOUD_SHA:
        raise ValueError("cloud_haze_v2 sha mismatch")
    if file_sha256(MANIFEST_20K) != TRAIN20K_SHA:
        raise ValueError("train_20k manifest sha mismatch")
    norm = NormStats.from_json(NORM_PATH, expected_sha256=NORM_SHA)
    if source_sha256() != CLOUD_SHA:
        raise ValueError("cloud source sha mismatch")
    from v72_data import ForTyV72Dataset
    ds = ForTyV72Dataset(MANIFEST_20K, "train", norm, data_root=DATA_ROOT,
                         storage="tar_npz", scale_mode="reflectance", mode=mode,
                         train_seed=SEED, epoch=epoch, augment_geom=True,
                         allow_test=False, verify_sha256=False)
    if len(ds) != 20000:
        raise ValueError(f"train_20k len={len(ds)}")
    return ds


def make_loader(ds, batch_size, epoch, seed=SEED, shuffle=True):
    ds.set_epoch(epoch)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed + epoch) if shuffle else None,
                      num_workers=2, pin_memory=False, prefetch_factor=1,
                      persistent_workers=False, drop_last=False)


def run_tsvit_patch(patch_size, warm_steps=50, timed_steps=200, accum=4, micro_bs=8):
    from tsvit_adapter import TSViTSeasonDense
    from v72_losses import masked_ce_loss
    from train_v72 import make_lr_lambda
    device = torch.device("cuda")
    seed_all(SEED)
    model = TSViTSeasonDense(patch_size=patch_size, img_res=128, num_classes=8,
                             num_frames=4, num_channels=10, dim=128, temporal_depth=4,
                             spatial_depth=4, heads=4, dim_head=32, mlp_dim=256,
                             dropout=0.1, emb_dropout=0.1, pool="cls").to(device)
    pc = model.parameter_counts()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    total_steps = 25 * 625  # 25 epochs x 20000/32
    warm = 3 * 625
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(total_steps, warm, 5e-4, 5e-6))
    ds = make_dataset("dual", epoch=1)
    loader = make_loader(ds, micro_bs, epoch=1, seed=SEED, shuffle=True)
    it = iter(loader)
    model.train()
    opt.zero_grad(set_to_none=True)
    losses = []

    def opt_step():
        for _ in range(accum):
            batch = next(it)
            clean = batch["s2_clean"].to(device).permute(0, 1, 4, 2, 3).contiguous()
            cloud = batch["s2_cloud"].to(device).permute(0, 1, 4, 2, 3).contiguous()
            target = batch["target"].to(device)
            valid = batch["valid_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lc = model(clean)
                lh = model(cloud)
                ce_c, _ = masked_ce_loss(lc, target, valid)
                ce_h, _ = masked_ce_loss(lh, target, valid)
                loss = (ce_c + ce_h) / accum
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite TSViT loss")
            loss.backward()
            losses.append(float(loss.detach().item()) * accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

    # preheat
    for _ in range(warm_steps):
        opt_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    reset_host_peak()
    t0 = time.perf_counter()
    for _ in range(timed_steps):
        opt_step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    samples_per_s = (32.0 * timed_steps) / dt
    out = {
        "patch_size": patch_size, "warmup_steps": warm_steps, "timed_steps": timed_steps,
        "micro_batch_size": micro_bs, "grad_accum": accum, "eff_batch_size": micro_bs * accum,
        "samples_per_s": float(samples_per_s),
        "sec_per_optimizer_step": dt / timed_steps,
        "timed_seconds": dt,
        "timed_samples": 32 * timed_steps,
        "loss_first": losses[0], "loss_last": losses[-1],
        "loss_finite": bool(np.isfinite(losses).all()),
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "host_memory_peak": host_peak_gb(),
        "torch_peak_vram_allocated_gb": float(torch.cuda.max_memory_allocated() / 2 ** 30),
        "params": pc,
        "model_config": model.config(),
        "protocol": {
            "precision": "bfloat16 autocast", "optimizer": "AdamW(lr=5e-4, wd=0.01)",
            "scheduler": "warmup 3ep + cosine to 5e-6 (15,625 total steps)",
            "dataloader": "real train_20k DataLoader batch=8 shuffle, num_workers=2, prefetch_factor=1, "
                          "persistent_workers=False, pin_memory=False",
            "step": "4 micro-batches x 8 = eff_bs 32 distinct samples; dual view clean+cloud; "
                    "CE_V(clean)+CE_V(cloud); one optimizer step; wall time includes data loading",
            "gpu_sync": "torch.cuda.synchronize() before/after timed 200 steps",
        },
    }
    del loader, it, ds, opt, sched, model
    torch.cuda.empty_cache()
    return out


def run_dualbn_smoke(steps=200):
    from dualbn_model import ForestUNetDualBN, DualBatchNorm2d
    from v72_losses import masked_ce_loss
    from train_v72 import make_lr_lambda
    device = torch.device("cuda")
    seed_all(SEED)
    net = ForestUNetDualBN(in_channels=40, num_classes=8, base_channels=16).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.0)
    total_steps = 25 * 625
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(total_steps, 625, 1e-3, 1e-5))
    ds = make_dataset("dual", epoch=1)
    loader = make_loader(ds, 32, epoch=1, seed=SEED, shuffle=True)
    it = iter(loader)
    net.train()
    losses = []
    torch.cuda.reset_peak_memory_stats()
    reset_host_peak()
    t0 = time.perf_counter()
    for step in range(steps):
        batch = next(it)
        from forty_adapter import flatten_s2
        xc = flatten_s2(batch["s2_clean"].to(device))
        xh = flatten_s2(batch["s2_cloud"].to(device))
        target = batch["target"].to(device)
        valid = batch["valid_mask"].to(device)
        opt.zero_grad(set_to_none=True)
        lc = net(xc, "clean")
        lh = net(xh, "cloud")
        ce_c, _ = masked_ce_loss(lc, target, valid)
        ce_h, _ = masked_ce_loss(lh, target, valid)
        loss = ce_c + ce_h
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite DualBN loss at step {step+1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        losses.append(float(loss.detach().item()))
        if (step + 1) % 50 == 0:
            print(f"[Q01a dualbn] step {step+1}/{steps} loss={losses[-1]:.5f}", flush=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    # verify clean/cloud BN independence
    bn_pairs = [(n, m) for n, m in net.named_modules() if isinstance(m, DualBatchNorm2d)]
    diff_max = 0.0
    changed_pairs = 0
    for n, m in bn_pairs:
        d = float((m.clean_bn.running_mean - m.cloud_bn.running_mean).abs().max().item())
        diff_max = max(diff_max, d)
        if not torch.equal(m.clean_bn.running_mean, m.cloud_bn.running_mean):
            changed_pairs += 1
    out = {
        "steps": steps, "elapsed_seconds": dt,
        "samples_per_s": float(32.0 * steps / dt),
        "loss_first": losses[0], "loss_last": losses[-1],
        "loss_mean_last20": float(np.mean(losses[-20:])),
        "loss_finite": bool(np.isfinite(losses).all()),
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "host_memory_peak": host_peak_gb(),
        "dual_bn_pairs": len(bn_pairs),
        "bn_pairs_with_distinct_running_mean": changed_pairs,
        "bn_clean_cloud_running_mean_max_abs_diff": diff_max,
        "params": net.parameter_counts(),
        "protocol": "ForestUNetDualBN strict float32 (TF32 disabled), Adam(lr=1e-3, wd=0), "
                    "warmup 1ep+cosine, bs=32, train_20k dual views, CE_clean+CE_cloud",
    }
    del loader, it, ds, opt, sched, net
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("tsvit", "dualbn"), default=None)
    args = ap.parse_args()
    QDIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    report = {"task": "Q01a", "generated_utc": utcnow(), "hostname": os.uname().nodename,
              "split": "validation", "official_test_accessed": False,
              "test_20148_accessed": False, "pastis_test_accessed": False,
              "strict_fp32_cloud_dualbn": True, "tsvit_bf16_allowed": True}
    if args.only in (None, "tsvit"):
        r4 = run_tsvit_patch(4)
        (QDIR / "q01a_tsvit_patch4.json").write_text(json.dumps(r4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[Q01a] patch4 samples/s=", r4["samples_per_s"], flush=True)
        r8 = run_tsvit_patch(8)
        (QDIR / "q01a_tsvit_patch8.json").write_text(json.dumps(r8, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[Q01a] patch8 samples/s=", r8["samples_per_s"], flush=True)
        if r4["samples_per_s"] >= 15.5:
            decision = "LOCK_PATCH4"; gate = "GREEN_PATCH4"
        elif r8["samples_per_s"] >= 11.0:
            decision = "LOCK_PATCH8"; gate = "YELLOW_FALLBACK_PATCH8"
        else:
            decision = "STOP_RED"; gate = "RED_PATCH8_LT_11_STOP"
        report["tsvit_gate"] = {
            "patch4": r4, "patch8": r8,
            "threshold_patch4_samples_per_s": 15.5, "threshold_patch8_samples_per_s": 11.0,
            "decision": decision, "gate": gate,
            "note": "patch4>=15.5 -> lock patch4 for all 7 TSViT groups; else lock patch8; "
                    "if patch8<11 stop and report for approval",
        }
    if args.only in (None, "dualbn"):
        rd = run_dualbn_smoke(200)
        (QDIR / "q01a_cloud_dualbn_smoke.json").write_text(json.dumps(rd, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["cloud_dualbn_smoke"] = rd
    report["elapsed_seconds"] = time.time() - t_all
    (QDIR / "q01a_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    L = ["# Q01a 门禁报告：TSViT 吞吐（patch=4 vs patch=8）与 Cloud Dual-BN 200-step smoke", ""]
    L.append(f"- 生成时间（UTC）：{report['generated_utc']}；主机：{report['hostname']}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`")
    if "tsvit_gate" in report:
        g = report["tsvit_gate"]
        L.append("")
        L.append("## TSViT 双视图 200-step 吞吐（50 步预热 + 200 步计时，含真实 DataLoader）")
        L.append("")
        L.append("| patch | samples/s | sec/step | 峰值显存 alloc/reserved (MB) | host RAM peak | 结论 |")
        L.append("|---:|---:|---:|---:|---:|---|")
        for key, p in (("patch4", 4), ("patch8", 8)):
            r = g[key]
            L.append(f"| {p} | {r['samples_per_s']:.3f} | {r['sec_per_optimizer_step']:.3f} | "
                     f"{r['peak_vram_allocated_mb']:.1f}/{r['peak_vram_reserved_mb']:.1f} | "
                     f"{r['host_memory_peak']} | loss {r['loss_first']:.4f}->{r['loss_last']:.4f} |")
        L.append("")
        L.append(f"- **门禁结果：{g['gate']} / {g['decision']}**（patch4 阈值 ≥15.5 samples/s；patch8 阈值 ≥11；若 <11 停机报批）")
    if "cloud_dualbn_smoke" in report:
        d = report["cloud_dualbn_smoke"]
        L.append("")
        L.append("## Cloud Dual-BN 200-step smoke（严格 float32，TF32 关闭）")
        L.append("")
        L.append(f"- steps={d['steps']}，耗时 {d['elapsed_seconds']:.1f}s，吞吐 {d['samples_per_s']:.1f} samples/s，"
                 f"loss {d['loss_first']:.4f}→{d['loss_last']:.4f}（末20均 {d['loss_mean_last20']:.4f}），finite={d['loss_finite']}")
        L.append(f"- 峰值显存 allocated {d['peak_vram_allocated_mb']:.1f} MB / reserved {d['peak_vram_reserved_mb']:.1f} MB；"
                 f"host RAM peak {d['host_memory_peak']}；DualBN pairs={d['dual_bn_pairs']}，"
                 f"running_mean 不同的配对={d['bn_pairs_with_distinct_running_mean']}，"
                 f"clean/cloud running_mean 最大差={d['bn_clean_cloud_running_mean_max_abs_diff']:.6g}")
    L.append("")
    (QDIR / "q01a_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "gate": report.get("tsvit_gate", {}).get("gate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
