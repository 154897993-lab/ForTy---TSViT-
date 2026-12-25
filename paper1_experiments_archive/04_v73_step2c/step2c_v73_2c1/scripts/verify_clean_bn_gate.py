"""Step 2C-1 Unit Test 8 (verify_clean_bn_gate.py): Clean-BN & alpha gate.

Verifies:
  1. Frozen cloud_haze_v2.py SHA-256 == 19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da.
  2. During x_clean forward, all 18 BatchNorm2d running_mean / running_var update.
  3. During x_cloud forward under clean_bn_cloud_forward(net):
     - Every BatchNorm2d remains in training=True mode (NEVER bn.eval()) with momentum=0.0.
     - running_mean, running_var, and num_batches_tracked change by strictly 0.0 (bitwise equal).
  4. Sentinel test: replacing all 18 BN running_mean/running_var with extreme sentinel values
     (+12345.67 / +98765.43) and re-running x_cloud under clean_bn_cloud_forward(net) produces
     bitwise identical logits (max_abs_diff == 0.0) and leaves sentinels strictly unchanged.
  5. Loss weighting alpha in {0.0, 0.2, 1.0} and lambda in {0.0, 1.0} matches exact formula
     and backward gradients are finite.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c1")
REPO = WORK / "repo"
sys.path.insert(0, str(REPO))

import cloud_haze_v2 as cloud  # noqa: E402
from forest_unet import ForestUNet  # noqa: E402
from train_v72 import clean_bn_cloud_forward  # noqa: E402
from v72_losses import compute_v72_loss  # noqa: E402

EXPECTED_CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"


def main() -> None:
    cloud_sha = cloud.source_sha256()
    assert cloud_sha == EXPECTED_CLOUD_SHA, f"cloud_haze_v2 SHA mismatch: {cloud_sha}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261113)
    net = ForestUNet(in_channels=40, num_classes=8, base_channels=16, use_edge=False).to(device)
    net.train()

    bns = [(name, m) for name, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bns) == 18, f"Expected 18 BatchNorm2d layers, got {len(bns)}"

    x_clean = torch.randn(4, 40, 128, 128, device=device)
    x_cloud = torch.randn(4, 40, 128, 128, device=device) * 3.5 + 2.0

    # 1) Clean forward must update BN running stats
    init_means = {n: m.running_mean.detach().clone() for n, m in bns}
    logits_clean = net(x_clean)
    assert torch.isfinite(logits_clean).all()
    clean_deltas = {n: float((m.running_mean - init_means[n]).abs().max().item()) for n, m in bns}
    assert all(d > 0.0 for d in clean_deltas.values()), "x_clean failed to update BN running_mean"

    # Snapshot after x_clean
    snap = {
        n: (m.running_mean.detach().clone(),
            m.running_var.detach().clone(),
            m.num_batches_tracked.detach().clone())
        for n, m in bns
    }

    # 2) Cloud forward under clean_bn_cloud_forward: hook asserts training=True & momentum=0.0
    hook_records = []
    handles = []
    for name, m in bns:
        def _pre_hook(mod, _inp, n=name):
            hook_records.append((n, bool(mod.training), mod.momentum))
        handles.append(m.register_forward_pre_hook(_pre_hook))

    try:
        with clean_bn_cloud_forward(net):
            logits_cloud = net(x_cloud)
    finally:
        for h in handles:
            h.remove()

    assert len(hook_records) == 18, f"Expected 18 BN hook calls, got {len(hook_records)}"
    assert all(tr is True and mom == 0.0 for _, tr, mom in hook_records), (
        f"Clean-BN hook violation (must have training=True, momentum=0.0): {hook_records[:3]}"
    )

    max_mean_diff = 0.0
    max_var_diff = 0.0
    max_nbt_diff = 0
    for n, m in bns:
        rm, rv, nbt = snap[n]
        assert torch.equal(m.running_mean, rm), f"{n}: running_mean changed during x_cloud!"
        assert torch.equal(m.running_var, rv), f"{n}: running_var changed during x_cloud!"
        assert torch.equal(m.num_batches_tracked, nbt), f"{n}: num_batches_tracked changed!"
        assert m.momentum == 0.1, f"{n}: momentum not restored to 0.1 ({m.momentum})"
        max_mean_diff = max(max_mean_diff, float((m.running_mean - rm).abs().max().item()))
        max_var_diff = max(max_var_diff, float((m.running_var - rv).abs().max().item()))
        max_nbt_diff = max(max_nbt_diff, int((m.num_batches_tracked - nbt).abs().max().item()))

    # 3) Sentinel test: overwrite running_mean/running_var with extreme values and re-run x_cloud
    SENTINEL_MEAN = 12345.67
    SENTINEL_VAR = 98765.43
    with torch.no_grad():
        for _, m in bns:
            m.running_mean.fill_(SENTINEL_MEAN)
            m.running_var.fill_(SENTINEL_VAR)

    with clean_bn_cloud_forward(net):
        logits_cloud_sentinel = net(x_cloud)

    sentinel_output_max_diff = float((logits_cloud - logits_cloud_sentinel).abs().max().item())
    assert torch.equal(logits_cloud, logits_cloud_sentinel), (
        f"Sentinel test FAILED: x_cloud output changed by {sentinel_output_max_diff}!"
    )
    for n, m in bns:
        assert bool((m.running_mean == SENTINEL_MEAN).all()), f"{n}: sentinel running_mean modified!"
        assert bool((m.running_var == SENTINEL_VAR).all()), f"{n}: sentinel running_var modified!"

    # 4) Verify loss formulas for alpha=0.0, 0.2, 1.0 and backward finite
    target = torch.randint(0, 8, (4, 128, 128), device=device)
    valid = torch.ones((4, 128, 128), dtype=torch.bool, device=device)
    loss_checks = {}
    for alpha, lam in ((0.0, 1.0), (0.2, 1.0), (1.0, 1.0), (0.2, 0.0)):
        bd = compute_v72_loss(
            "CAC", logits_clean, target, valid,
            logits_cloud=logits_cloud, epoch_progress=2.0, warmup_epochs=2.0,
            cloud_ce_weight=alpha, kl_weight=lam,
        )
        expected_total = bd.ce_clean + alpha * bd.ce_cloud + bd.eta * lam * bd.aux_term
        err = abs(float(bd.total.item()) - expected_total)
        assert err < 1e-5, f"Loss formula mismatch for alpha={alpha}, lam={lam}: {err}"
        loss_checks[f"alpha_{alpha}_lam_{lam}"] = {
            "total": float(bd.total.item()), "ce_clean": bd.ce_clean,
            "ce_cloud": bd.ce_cloud, "aux": bd.aux_term, "formula_err": err,
        }

    # 5) Fresh clean -> clean_bn(cloud) -> backward check (exact training sequence)
    with torch.no_grad():
        for n, m in bns:
            rm, rv, nbt = snap[n]
            m.running_mean.copy_(rm)
            m.running_var.copy_(rv)
            m.num_batches_tracked.copy_(nbt)
    net.zero_grad(set_to_none=True)
    lc_bw = net(x_clean)
    with clean_bn_cloud_forward(net):
        lcl_bw = net(x_cloud)
    bd0 = compute_v72_loss(
        "CAC", lc_bw, target, valid,
        logits_cloud=lcl_bw, epoch_progress=2.0, warmup_epochs=2.0,
        cloud_ce_weight=0.0, kl_weight=1.0,
    )
    bd0.total.backward()
    grads_finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in net.parameters())
    assert grads_finite, "Non-finite or missing gradients in Clean-BN backward"

    receipt = {
        "test": "verify_clean_bn_gate_unit_test_8",
        "passed": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "cloud_haze_v2_sha256": cloud_sha,
        "bn_layers_verified": len(bns),
        "all_bn_training_true_during_x_cloud": True,
        "all_bn_momentum_zero_during_x_cloud": True,
        "x_cloud_running_mean_max_abs_diff": max_mean_diff,
        "x_cloud_running_var_max_abs_diff": max_var_diff,
        "x_cloud_num_batches_tracked_diff": max_nbt_diff,
        "sentinel_running_mean": SENTINEL_MEAN,
        "sentinel_running_var": SENTINEL_VAR,
        "sentinel_x_cloud_logits_max_abs_diff": sentinel_output_max_diff,
        "sentinel_x_cloud_logits_bitwise_equal": True,
        "grads_finite_alpha0_lam1": grads_finite,
        "loss_checks": loss_checks,
    }
    out = WORK / "verify_clean_bn_gate.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
