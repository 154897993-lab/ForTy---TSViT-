#!/usr/bin/env python3
"""Q01c: MT-sup (E04) mandatory self-check before 25-epoch training.

(1) Unit tests on frozen L_cm formula:
    - identical probabilities -> L_cm == 0
    - different one-hot probabilities -> L_cm == 2
    - doubling valid pixels leaves L_cm unchanged (valid-pixel mean)
    - invalid pixels do not affect L_cm
(2) First 50 real training steps (train_20k, seed 20261113, bs=32, protocol optimizer/schedule):
    record at the final shared segmentation head (net.head):
      r_L = lambda_cm * L_cm / (L_ce + eps)
      r_G = ||grad(lambda_cm*L_cm)||_2 / (||grad(L_ce)||_2 + eps)
    and estimate one-seed 25-epoch training wall time.
Stops with nonzero exit only if unit tests fail / non-finite / ratio outside hard [1e-4, 10].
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

OLD = Path("/home/ubuntu/paper1-v72/ext_v31_ocm_r")
REPO = OLD / "repo"
OUT = Path("/home/ubuntu/paper1-v72/ext_v31_all")
for p in (str(REPO), str(OUT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from novel_losses import masked_complementary_l2, mt_sup_lcm_from_logits  # noqa: E402
from train_standard_method import (check_frozen_inputs, make_mt_mask, make_train_ds,  # noqa: E402
                                   seed_all, train_loader)
from forest_unet import ForestUNet  # noqa: E402
from forty_adapter import flatten_s2  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402
from train_v72 import make_lr_lambda  # noqa: E402

QDIR = OUT / "Q01c"
SEED = 20261113
BATCH = 32
STEPS = 50
LAMBDA_CM = 1.0
EPS = 1e-8


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unit_tests():
    dev = torch.device("cpu")
    torch.manual_seed(0)
    # 1) identical probabilities -> 0
    logits = torch.randn(2, 8, 4, 4, device=dev)
    p = torch.softmax(logits, dim=1)
    valid = torch.zeros(2, 4, 4, dtype=torch.bool, device=dev)
    valid[:, :2, :] = True
    l_same = masked_complementary_l2(p, p.clone(), valid)
    # 2) different one-hot -> 2
    p1 = torch.zeros(1, 8, 4, 4, device=dev); p2 = torch.zeros(1, 8, 4, 4, device=dev)
    p1[:, 0, :, :] = 1.0; p2[:, 1, :, :] = 1.0
    v2 = torch.ones(1, 4, 4, dtype=torch.bool, device=dev)
    l_onehot = masked_complementary_l2(p1, p2, v2)
    # 3) doubling valid pixels leaves mean unchanged
    base = torch.rand(1, 8, 4, 4, device=dev)
    base = base / base.sum(dim=1, keepdim=True)
    other = torch.rand(1, 8, 4, 4, device=dev)
    other = other / other.sum(dim=1, keepdim=True)
    v3 = torch.zeros(1, 4, 4, dtype=torch.bool, device=dev); v3[:, :2, :] = True
    l3 = masked_complementary_l2(base, other, v3)
    l3_double = masked_complementary_l2(torch.cat([base, base], dim=2), torch.cat([other, other], dim=2),
                                        torch.cat([v3, v3], dim=1))
    # 4) invalid pixels ignored
    bad = torch.rand(1, 8, 4, 4, device=dev); bad = bad / bad.sum(dim=1, keepdim=True)
    v4 = v3.clone()
    base_mod = base.clone(); other_mod = other.clone()
    base_mod[~v4.unsqueeze(1).expand_as(base_mod)] = bad[~v4.unsqueeze(1).expand_as(bad)]
    other_mod[~v4.unsqueeze(1).expand_as(other_mod)] = 0.0
    l4 = masked_complementary_l2(base_mod, other_mod, v4)
    checks = {
        "same_prob_lcm": float(l_same.item()),
        "same_prob_is_zero": bool(abs(float(l_same.item())) == 0.0),
        "onehot_lcm": float(l_onehot.item()),
        "onehot_is_two": bool(abs(float(l_onehot.item()) - 2.0) < 1e-6),
        "valid_lcm_base": float(l3.item()),
        "valid_lcm_doubled": float(l3_double.item()),
        "double_valid_invariant": bool(abs(float(l3.item()) - float(l3_double.item())) < 1e-7),
        "invalid_perturb_lcm": float(l4.item()),
        "invalid_ignored": bool(abs(float(l4.item()) - float(l3.item())) < 1e-7),
        "base_reference_lcm": float(l3.item()),
    }
    # gradient retention through both branches using symmetric random logits
    w = torch.randn(2, 8, 4, 4, requires_grad=True)
    p1g = torch.softmax(w, dim=1); p2g = torch.softmax(w * 0.5 + 0.1, dim=1)
    lcm_g = masked_complementary_l2(p1g, p2g, valid)
    g = torch.autograd.grad(lcm_g, w)[0]
    checks["grad_finite"] = bool(torch.isfinite(g).all())
    checks["grad_nonzero"] = bool(g.abs().sum().item() > 0)
    checks["all_passed"] = bool(checks["same_prob_is_zero"] and checks["onehot_is_two"]
                                and checks["double_valid_invariant"] and checks["invalid_ignored"]
                                and checks["grad_finite"] and checks["grad_nonzero"])
    return checks


def main():
    QDIR.mkdir(parents=True, exist_ok=True)
    report = {"task": "Q01c", "generated_utc": utcnow(), "hostname": os.uname().nodename,
              "split": "validation", "official_test_accessed": False,
              "test_20148_accessed": False, "pastis_test_accessed": False}
    ut = unit_tests()
    report["unit_tests"] = ut
    log(f"UNIT_TESTS {ut}")
    if not ut["all_passed"]:
        report["gate"] = "FAIL_UNIT_TEST"
        (QDIR / "q01c_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Q01C_DONE gate=FAIL_UNIT_TEST", flush=True)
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
    head_params = list(net.head.parameters())
    head_names = [n for n, _ in net.head.named_parameters()]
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
        D = make_mt_mask(batch, SEED, 1, device)
        x1 = x_cloud * D
        x2 = x_cloud * (1.0 - D)
        optimizer.zero_grad(set_to_none=True)
        zc = net(x_clean); z1 = net(x1); z2 = net(x2)
        ce_c, _ = masked_ce_loss(zc, target, valid)
        ce_1, _ = masked_ce_loss(z1, target, valid)
        ce_2, _ = masked_ce_loss(z2, target, valid)
        l_ce = ce_c + 0.5 * (ce_1 + ce_2)
        l_cm = mt_sup_lcm_from_logits(z1, z2, valid)
        total = l_ce + LAMBDA_CM * l_cm
        if not bool(torch.isfinite(total)):
            raise RuntimeError(f"non-finite loss at Q01c step {step}")
        g_ce = torch.autograd.grad(l_ce, head_params, retain_graph=True, allow_unused=True)
        g_cm = torch.autograd.grad(LAMBDA_CM * l_cm, head_params, retain_graph=True, allow_unused=True)
        norm_ce = math.sqrt(sum(0.0 if g is None else float(g.detach().pow(2).sum().item()) for g in g_ce))
        norm_cm = math.sqrt(sum(0.0 if g is None else float(g.detach().pow(2).sum().item()) for g in g_cm))
        r_L = float((LAMBDA_CM * l_cm / (l_ce + EPS)).item())
        r_G = float(norm_cm / (norm_ce + EPS))
        del g_ce, g_cm
        total.backward()
        grad_all = []
        for pname, p_ in net.named_parameters():
            if p_.grad is not None:
                grad_all.append(float(p_.grad.detach().pow(2).sum().item()))
        grad_norm = math.sqrt(sum(grad_all))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        row = {"step": step, "l_ce": float(l_ce.item()), "l_cm": float(l_cm.item()),
               "total": float(total.item()), "r_L": r_L, "r_G": r_G,
               "head_grad_norm_ce": norm_ce, "head_grad_norm_cm": norm_cm,
               "total_grad_norm_preclip": grad_norm,
               "lr": float(scheduler.get_last_lr()[0])}
        rows.append(row)
        if step <= 5 or step % 10 == 0 or step == STEPS:
            log(f"Q01c step {step}/{STEPS} L_ce={row['l_ce']:.5f} L_cm={row['l_cm']:.5f} "
                f"r_L={r_L:.5g} r_G={r_G:.5g} lr={row['lr']:.3e}")
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    est_one_seed = elapsed / STEPS * total_steps
    rls = [r["r_L"] for r in rows]; rgs = [r["r_G"] for r in rows]
    rl_min, rl_max = min(rls), max(rls)
    rg_min, rg_max = min(rgs), max(rgs)
    finite_all = all(math.isfinite(r["total"]) for r in rows)
    abnormal = (not finite_all) or any((x < 1e-4 or x > 10.0) for x in rls + rgs)
    ref_ok = (rl_min >= 0.01 and rl_max <= 0.30 and rg_min >= 0.01 and rg_max <= 1.0)
    gate = "STOP_RED" if abnormal else ("PASS" if est_one_seed <= 6 * 3600 else "PASS_SLOW_GT_6H")
    report.update({
        "gate": gate, "seed": SEED, "batch_size": BATCH, "steps": STEPS,
        "lambda_cm": LAMBDA_CM, "steps_per_epoch": steps_per_epoch, "total_steps_25ep": total_steps,
        "elapsed_50step_seconds": elapsed, "estimated_one_seed_25ep_hours": est_one_seed / 3600.0,
        "r_L_min": rl_min, "r_L_max": rl_max, "r_L_mean": float(np.mean(rls)),
        "r_G_min": rg_min, "r_G_max": rg_max, "r_G_mean": float(np.mean(rgs)),
        "reference_ranges": {"r_L": [0.01, 0.30], "r_G": [0.01, 1.0]},
        "reference_range_ok": bool(ref_ok),
        "hard_abnormal_1e-4_to_10": bool(abnormal),
        "head_param_names": head_names,
        "peak_vram_allocated_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20),
        "peak_vram_reserved_mb": float(torch.cuda.max_memory_reserved() / 2 ** 20),
        "rows": rows,
    })
    (QDIR / "q01c_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (QDIR / "q01c_50steps.csv").open("w", encoding="utf-8") as f:
        f.write("step,l_ce,l_cm,total,r_L,r_G,lr\n")
        for r in rows:
            f.write(f"{r['step']},{r['l_ce']:.8f},{r['l_cm']:.8f},{r['total']:.8f},"
                    f"{r['r_L']:.8g},{r['r_G']:.8g},{r['lr']:.8g}\n")
    L = ["# Q01c 报告：MT-sup 单元自检与前 50 步诊断", "",
         f"- 生成时间（UTC）：{report['generated_utc']}；主机：{report['hostname']}",
         "- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`",
         f"- 单元测试：same_prob L_cm={ut['same_prob_lcm']}（要求 0）；different one-hot L_cm={ut['onehot_lcm']}（要求 2）；"
         f"有效像素翻倍不变={ut['double_valid_invariant']}；无效像素隔离={ut['invalid_ignored']}；"
         f"梯度有限/非零={ut['grad_finite']}/{ut['grad_nonzero']}；all_passed={ut['all_passed']}",
         f"- 50 步 real train_20k（seed {SEED}, bs={BATCH}）：耗时 {elapsed:.1f}s，"
         f"估算单种子 25 轮训练 {est_one_seed/3600:.2f} h",
         f"- 最后共享分割头 head：r_L ∈ [{rl_min:.5g}, {rl_max:.5g}]（均值 {np.mean(rls):.5g}）；"
         f"r_G ∈ [{rg_min:.5g}, {rg_max:.5g}]（均值 {np.mean(rgs):.5g}）",
         f"- 参考区 r_L 0.01–0.30 / r_G 0.01–1.0：{'在参考区内' if ref_ok else '偏离参考区（仅记录，不据此调参）'}；"
         f"硬异常阈值 [1e-4, 10]：{'触发停机' if abnormal else '未触发'}",
         f"- 门禁：**{gate}**"]
    (QDIR / "q01c_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"Q01C_DONE gate={gate} est_h={est_one_seed/3600:.2f} rL=[{rl_min:.4g},{rl_max:.4g}] rG=[{rg_min:.4g},{rg_max:.4g}]")
    if abnormal:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
