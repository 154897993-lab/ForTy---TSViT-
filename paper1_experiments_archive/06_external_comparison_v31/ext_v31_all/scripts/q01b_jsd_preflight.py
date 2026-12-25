#!/usr/bin/env python3
"""Q01b Cloud-JSD speed/sanity extension (E03 pre-training check).

(1) Formula assertions: identical distributions jsd == 0 (float tol), different one-hot jsd ~= ln 2;
    both view branches receive nonzero finite gradients; invalid pixels do not affect jsd.
(2) 50 real train_20k optimizer steps (seed 20261113, bs=32) with the frozen E03 protocol:
    CE_V(clean)+CE_V(cloud)+eta(e)*1.0*JSD, eta(e)=min(1,e/2) (epoch 1 -> 0.5);
    records loss components, throughput, one-seed 25-epoch estimate, peak VRAM.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from novel_losses import jsd_symmetric_loss  # noqa: E402
from train_standard_method import (check_frozen_inputs, make_train_ds, seed_all,  # noqa: E402
                                   train_loader)
from forest_unet import ForestUNet  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from v72_losses import kl_rampup_eta, masked_ce_loss  # noqa: E402
from train_v72 import make_lr_lambda  # noqa: E402

QDIR = OUT / "Q01b_jsd"
SEED = 20261113
BATCH = 32
STEPS = 50
LAMBDA_JSD = 1.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def formula_tests():
    v = torch.ones(1, 4, 4, dtype=torch.bool)
    torch.manual_seed(0)
    z = torch.randn(1, 8, 4, 4, requires_grad=True)
    same = jsd_symmetric_loss(z, z.clone(), v)
    a = torch.full((1, 8, 4, 4), -100.0); a[:, 0] = 100.0
    b = torch.full((1, 8, 4, 4), -100.0); b[:, 1] = 100.0
    onehot = jsd_symmetric_loss(a, b, v)
    z2 = torch.randn(1, 8, 4, 4, requires_grad=True)
    j = jsd_symmetric_loss(z, z2, v)
    g1 = torch.autograd.grad(j, z, retain_graph=True)[0]
    g2 = torch.autograd.grad(j, z2)[0]
    vm = torch.zeros(1, 4, 4, dtype=torch.bool); vm[:, :2, :] = True
    j_iso1 = jsd_symmetric_loss(z.detach(), z2.detach(), vm)
    zb = z.detach().clone(); zb[~vm.unsqueeze(1).expand_as(zb)] = 1e3
    z2b = z2.detach().clone(); z2b[~vm.unsqueeze(1).expand_as(z2b)] = -1e3
    j_iso2 = jsd_symmetric_loss(zb, z2b, vm)
    out = {
        "same_dist_jsd": float(same.item()),
        "same_dist_ok_abs_lt_1e-6": bool(abs(float(same.item())) < 1e-6),
        "onehot_jsd": float(onehot.item()),
        "ln2": math.log(2.0),
        "onehot_ok_abs_lt_1e-4": bool(abs(float(onehot.item()) - math.log(2.0)) < 1e-4),
        "grad_clean_norm": float(g1.abs().sum().item()),
        "grad_cloud_norm": float(g2.abs().sum().item()),
        "grads_nonzero_finite": bool(torch.isfinite(g1).all() and torch.isfinite(g2).all()
                                     and float(g1.abs().sum()) > 0 and float(g2.abs().sum()) > 0),
        "invalid_isolation_diff": float(abs(float(j_iso1.item()) - float(j_iso2.item()))),
        "invalid_isolated": bool(abs(float(j_iso1.item()) - float(j_iso2.item())) < 1e-7),
    }
    out["all_passed"] = bool(out["same_dist_ok_abs_lt_1e-6"] and out["onehot_ok_abs_lt_1e-4"]
                             and out["grads_nonzero_finite"] and out["invalid_isolated"])
    return out


def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    report = {"task": "Q01b-JSD", "generated_utc": utcnow(), "hostname": os.uname().nodename,
              "split": "validation", "official_test_accessed": False,
              "test_20148_accessed": False, "pastis_test_accessed": False,
              "formula": "standard symmetric JSD: 0.5*[KL(p_clean||p_mix)+KL(p_cloud||p_mix)], "
                         "p_mix=0.5*(p_clean+p_cloud), explicit log_softmax implementation per user confirmation, "
                         "V==1 pixels mean, both branches keep gradients, eta(e)=min(1,e/2), lambda=1.0"}
    ft = formula_tests()
    report["formula_tests"] = ft
    log(f"JSD_FORMULA_TESTS {ft}")
    if not ft["all_passed"]:
        report["gate"] = "FAIL_FORMULA_TEST"
        (QDIR / "q01b_jsd_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Q01B_JSD_DONE gate=FAIL_FORMULA_TEST", flush=True)
        raise SystemExit(1)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    norm, cloud_sha = check_frozen_inputs("train_20k.csv")
    seed_all(SEED)
    net = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).to(device)
    train_ds = make_train_ds("20k", norm, SEED)
    loader = train_loader(train_ds, 1, SEED, BATCH)
    it = iter(loader)
    steps_per_epoch = math.ceil(len(train_ds) / BATCH)
    total_steps = 25 * steps_per_epoch
    warmup_steps = steps_per_epoch
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(total_steps, warmup_steps, 1e-3, 1e-5))
    rows = []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    net.train()
    for step in range(1, STEPS + 1):
        batch = next(it)
        valid = batch["valid_mask"].to(device, non_blocking=False).bool()
        if int(valid.sum().item()) == 0:
            continue
        target = batch["target"].to(device, non_blocking=False)
        x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=False)).float()
        x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=False)).float()
        optimizer.zero_grad(set_to_none=True)
        logits_c = net(x_clean)
        logits_h = net(x_cloud)
        ce_c, _ = masked_ce_loss(logits_c, target, valid)
        ce_h, _ = masked_ce_loss(logits_h, target, valid)
        jsd = jsd_symmetric_loss(logits_c, logits_h, valid)
        eta = kl_rampup_eta(1.0, 2.0)
        total = ce_c + ce_h + eta * LAMBDA_JSD * jsd
        if not bool(torch.isfinite(total)):
            raise RuntimeError(f"non-finite loss at Q01b-JSD step {step}")
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        rows.append({"step": step, "ce_clean": float(ce_c.item()), "ce_cloud": float(ce_h.item()),
                     "jsd": float(jsd.item()), "eta": eta, "total": float(total.item()),
                     "lr": float(scheduler.get_last_lr()[0])})
        if step <= 3 or step % 10 == 0 or step == STEPS:
            log(f"Q01b-JSD step {step}/{STEPS} ce_c={rows[-1]['ce_clean']:.4f} ce_h={rows[-1]['ce_cloud']:.4f} "
                f"jsd={rows[-1]['jsd']:.4f} total={rows[-1]['total']:.4f}")
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    est_one_seed = elapsed / STEPS * total_steps
    report.update({
        "gate": "PASS", "seed": SEED, "batch_size": BATCH, "steps": STEPS,
        "lambda_jsd": LAMBDA_JSD, "steps_per_epoch": steps_per_epoch,
        "total_steps_25ep": total_steps,
        "elapsed_50step_seconds": elapsed,
        "samples_per_s_50step": 32.0 * STEPS / elapsed,
        "estimated_one_seed_25ep_hours_train_only": est_one_seed / 3600.0,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "first": rows[0], "last": rows[-1], "rows": rows,
    })
    (QDIR / "q01b_jsd_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (QDIR / "q01b_jsd_50steps.csv").open("w", encoding="utf-8") as f:
        f.write("step,ce_clean,ce_cloud,jsd,eta,total,lr\n")
        for r in rows:
            f.write(f"{r['step']},{r['ce_clean']:.8f},{r['ce_cloud']:.8f},{r['jsd']:.8f},"
                    f"{r['eta']:.6f},{r['total']:.8f},{r['lr']:.8g}\n")
    L = ["# Q01b Cloud-JSD 预检报告（E03 前置）", "",
         f"- 生成时间（UTC）：{report['generated_utc']}；主机：{report['hostname']}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`",
         f"- 公式断言：same_dist JSD={ft['same_dist_jsd']:.3e}（ok={ft['same_dist_ok_abs_lt_1e-6']}）；"
         f"one-hot JSD={ft['onehot_jsd']:.7f} vs ln2={ft['ln2']:.7f}（ok={ft['onehot_ok_abs_lt_1e-4']}）；"
         f"双分支梯度非零有限={ft['grads_nonzero_finite']}；无效像元隔离={ft['invalid_isolated']}",
         f"- 50 步 real train_20k（seed {SEED}, bs={BATCH}）：耗时 {elapsed:.1f}s（{32.0*STEPS/elapsed:.2f} samples/s），"
         f"估算单种子 25 轮训练 {est_one_seed/3600:.2f} h（仅训练，不含评测）",
         f"- 峰值显存 {report['peak_vram_allocated_mb']:.1f} / {report['peak_vram_reserved_mb']:.1f} MB；"
         f"loss first={rows[0]['total']:.4f} last={rows[-1]['total']:.4f}",
         f"- 门禁：**PASS**"]
    (QDIR / "q01b_jsd_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"Q01B_JSD_DONE gate=PASS elapsed={elapsed:.1f}s est_h={est_one_seed/3600:.2f} peak={report['peak_vram_allocated_mb']:.0f}/{report['peak_vram_reserved_mb']:.0f}MB")


if __name__ == "__main__":
    main()
