"""Step 2C-3 mandatory gate unit test: frozen A + gated residual adapter.

Checks (adapter modes: bottleneck / multiscale / multiscale_plus):
  1. cloud_haze_v2.source_sha256() == 19b34161...;
  2. native zero-init: model(x) is BITWISE identical to frozen A(x);
  3. gate forced to exactly 0 (gate_threshold=1.01) with RANDOMISED adapters:
     model(x) is still bitwise identical to A(x);
  4. three fake training steps (exact 2C-3 loss, total.backward(), step):
     - every backbone_a parameter and all 18 BN running_mean / running_var /
       num_batches_tracked change by strictly 0.0 (bitwise);
     - gate and adapter gradients are finite and non-zero (they really update);
  5. a 44-channel input raises ValueError (SCG rejects_44_channel_input).

Writes verify_frozen_a_gate.json with passed=true only if every assertion holds.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

WORK = Path("/home/ubuntu/paper1-v72/step2c_v73_2c3")
REPO = WORK / "repo"
sys.path.insert(0, str(REPO))

import cloud_haze_v2 as cloud  # noqa: E402
from forest_unet import ForestUNet  # noqa: E402
from gated_adapter_unet import FrozenAWithGatedAdapter  # noqa: E402
from v72_losses import masked_ce_loss  # noqa: E402

EXPECTED_CLOUD_SHA = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"
A_CKPT = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/train/A/best.pt")
MODES = ("bottleneck", "multiscale", "multiscale_plus")


def masked_kl(logits_teacher: torch.Tensor, logits_student: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    v = valid_mask.bool()
    if int(v.sum().item()) == 0:
        return logits_student.new_zeros((), dtype=torch.float32)
    t_v = logits_teacher.float().movedim(1, -1)[v]
    s_v = logits_student.float().movedim(1, -1)[v]
    with torch.no_grad():
        log_pt = F.log_softmax(t_v.detach(), dim=-1)
        pt = log_pt.exp()
    log_ps = F.log_softmax(s_v, dim=-1)
    return (pt * (log_pt - log_ps)).sum(dim=-1).mean()


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def load_a_checkpoint() -> dict:
    ckpt = torch.load(A_CKPT, map_location="cpu", weights_only=True)
    assert ckpt.get("group") == "A", f"Expected group A, got {ckpt.get('group')!r}"
    return ckpt


def build_reference(a_ckpt: dict, device: torch.device) -> ForestUNet:
    ref = ForestUNet(**a_ckpt["model_config"]).to(device)
    ref.load_state_dict(a_ckpt["state_dict"], strict=True)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def backbone_snapshot(model: FrozenAWithGatedAdapter):
    params = {name: p.detach().clone() for name, p in model.backbone_a.named_parameters()}
    bns = {name: m for name, m in model.backbone_a.named_modules() if isinstance(m, nn.BatchNorm2d)}
    stats = {
        name: (m.running_mean.detach().clone(),
               m.running_var.detach().clone(),
               m.num_batches_tracked.detach().clone())
        for name, m in bns.items()
    }
    return params, stats


def assert_backbone_unchanged(model, params0, stats0, mode: str) -> dict:
    max_param_diff = 0.0
    for name, p in model.backbone_a.named_parameters():
        before = params0[name]
        if not bitwise_equal(p.detach(), before):
            raise AssertionError(f"[{mode}] backbone parameter changed: {name}")
        max_param_diff = max(max_param_diff, float((p.detach() - before).abs().max().item()))
    bns = {name: m for name, m in model.backbone_a.named_modules() if isinstance(m, nn.BatchNorm2d)}
    if len(bns) != 18:
        raise AssertionError(f"[{mode}] expected 18 BatchNorm2d, got {len(bns)}")
    max_mean_diff = max_var_diff = 0.0
    max_nbt_diff = 0
    for name, m in bns.items():
        rm, rv, nbt = stats0[name]
        if not bitwise_equal(m.running_mean, rm):
            raise AssertionError(f"[{mode}] {name}: running_mean changed")
        if not bitwise_equal(m.running_var, rv):
            raise AssertionError(f"[{mode}] {name}: running_var changed")
        if not torch.equal(m.num_batches_tracked, nbt):
            raise AssertionError(f"[{mode}] {name}: num_batches_tracked changed")
        max_mean_diff = max(max_mean_diff, float((m.running_mean - rm).abs().max().item()))
        max_var_diff = max(max_var_diff, float((m.running_var - rv).abs().max().item()))
        max_nbt_diff = max(max_nbt_diff, int((m.num_batches_tracked - nbt).abs().max().item()))
    return {
        "backbone_params_bitwise_unchanged": True,
        "backbone_param_max_abs_diff": max_param_diff,
        "bn_layers": len(bns),
        "bn_running_mean_max_abs_diff": max_mean_diff,
        "bn_running_var_max_abs_diff": max_var_diff,
        "bn_num_batches_tracked_max_abs_diff": max_nbt_diff,
    }


def run_mode(mode: str, a_ckpt: dict, device: torch.device, x: torch.Tensor, x_cloud: torch.Tensor) -> dict:
    torch.manual_seed(20261113)
    model = FrozenAWithGatedAdapter(a_ckpt, mode=mode).to(device)
    ref = build_reference(a_ckpt, device)

    frozen = all(not p.requires_grad for p in model.backbone_a.parameters())
    assert frozen, f"[{mode}] backbone_a still has trainable parameters"
    bns = [m for m in model.backbone_a.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bns) == 18, f"[{mode}] expected 18 BN, got {len(bns)}"

    # --- 1) native zero-init: bitwise identical to A(x) ---
    model.train()
    assert model.backbone_a.training is False, f"[{mode}] backbone not eval after model.train()"
    assert all(m.training is False for m in bns), f"[{mode}] BN left train() after model.train()"
    model.eval()
    with torch.no_grad():
        y_model = model(x)
        y_ref = ref(x)
    assert y_model.shape == y_ref.shape, f"[{mode}] output shape mismatch"
    init_diff = float((y_model - y_ref).abs().max().item())
    assert bitwise_equal(y_model, y_ref), f"[{mode}] init not bitwise equal, max_abs_diff={init_diff}"

    # --- 2) forced g = 0 with randomised adapters ---
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.normal_(0.0, 0.05)
    model.gate_threshold = 1.01
    model.eval()
    with torch.no_grad():
        y_forced = model(x)
    forced_diff = float((y_forced - y_ref).abs().max().item())
    assert bitwise_equal(y_forced, y_ref), f"[{mode}] forced g=0 not bitwise equal, max_abs_diff={forced_diff}"
    model.gate_threshold = 0.0

    # --- 3) three fake training steps with the exact 2C-3 loss ---
    torch.manual_seed(20261113)
    model = FrozenAWithGatedAdapter(a_ckpt, mode=mode).to(device)
    model.train()
    params0, stats0 = backbone_snapshot(model)
    trainable = model.trainable_parameters()
    optimizer = torch.optim.Adam(trainable, lr=1e-4, weight_decay=0.0)
    target = torch.randint(0, 8, (x.shape[0], 128, 128), device=device)
    valid = torch.ones((x.shape[0], 128, 128), dtype=torch.bool, device=device)
    grad_capture = None
    losses = []
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits_a_clean = model.backbone_a(x).float()
        _, g_clean = model.gate(x)
        loss_clean = 1.0 * g_clean.mean()
        logits_cloud, gate_logit_cloud, g_cloud = model(x_cloud, return_gate=True)
        ce_cloud, _ = masked_ce_loss(logits_cloud, target, valid)
        kl_cloud = masked_kl(logits_a_clean, logits_cloud, valid)
        bce_cloud = F.binary_cross_entropy_with_logits(
            gate_logit_cloud, torch.ones_like(gate_logit_cloud))
        total = loss_clean + ce_cloud + 1.0 * kl_cloud + bce_cloud
        assert bool(torch.isfinite(total)), f"[{mode}] non-finite loss at step {step}"
        total.backward()
        if step == 2:
            gate_grads = [p.grad for n, p in model.named_parameters()
                          if n.startswith("gate.") and p.requires_grad]
            adapter_grads = [p.grad for n, p in model.named_parameters()
                             if n.startswith("adapter_") and p.requires_grad]
            assert all(g is not None for g in gate_grads + adapter_grads), f"[{mode}] missing grads"
            gate_finite = all(bool(torch.isfinite(g).all()) for g in gate_grads)
            adapter_finite = all(bool(torch.isfinite(g).all()) for g in adapter_grads)
            assert gate_finite and adapter_finite, f"[{mode}] non-finite trainable grads"
            gate_max = max(float(g.abs().max().item()) for g in gate_grads)
            adapter_max = max(float(g.abs().max().item()) for g in adapter_grads)
            adapter_nonzero = sum(1 for g in adapter_grads if float(g.abs().sum().item()) > 0.0)
            gate_nonzero = sum(1 for g in gate_grads if float(g.abs().sum().item()) > 0.0)
            assert gate_max > 0.0, f"[{mode}] gate gradients are identically zero"
            assert adapter_max > 0.0, f"[{mode}] adapter gradients are identically zero"
            grad_capture = {
                "gate_params": len(gate_grads),
                "gate_params_with_nonzero_grad": gate_nonzero,
                "gate_grad_max_abs": gate_max,
                "gate_grads_finite": gate_finite,
                "adapter_params": len(adapter_grads),
                "adapter_params_with_nonzero_grad": adapter_nonzero,
                "adapter_grad_max_abs": adapter_max,
                "adapter_grads_finite": adapter_finite,
            }
        torch.nn.utils.clip_grad_norm_(trainable, 10.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(total.item()))

    frozen_report = assert_backbone_unchanged(model, params0, stats0, mode)
    assert grad_capture is not None

    # --- 4) 44-channel input must raise ValueError ---
    rejects_44 = False
    try:
        model(torch.zeros((1, 44, 128, 128), device=device))
    except ValueError:
        rejects_44 = True
    assert rejects_44, f"[{mode}] model accepted a 44-channel input"

    return {
        "mode": mode,
        "backbone_parameters_requires_grad_false": frozen,
        "bn_layers": len(bns),
        "backbone_eval_after_model_train": True,
        "init_vs_A_bitwise_equal": True,
        "init_vs_A_max_abs_diff": init_diff,
        "forced_g0_random_adapters_bitwise_equal": True,
        "forced_g0_random_adapters_max_abs_diff": forced_diff,
        "fake_train_steps": 3,
        "fake_train_losses": [round(v, 6) for v in losses],
        **frozen_report,
        **grad_capture,
        "rejects_44_channel_input": rejects_44,
    }


def main() -> None:
    cloud_sha = cloud.source_sha256()
    assert cloud_sha == EXPECTED_CLOUD_SHA, f"cloud_haze_v2 SHA mismatch: {cloud_sha}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261113)
    a_ckpt = load_a_checkpoint()
    x = torch.randn(2, 40, 128, 128, device=device)
    x_cloud = torch.randn(2, 40, 128, 128, device=device) * 3.5 + 2.0

    reports = {mode: run_mode(mode, a_ckpt, device, x, x_cloud) for mode in MODES}

    receipt = {
        "test": "verify_frozen_a_gate",
        "passed": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "a_checkpoint": str(A_CKPT),
        "a_checkpoint_group": a_ckpt.get("group"),
        "a_checkpoint_seed": a_ckpt.get("seed"),
        "cloud_haze_v2_sha256": cloud_sha,
        "cloud_haze_v2_hash_ok": True,
        "modes": reports,
    }
    out = WORK / "verify_frozen_a_gate.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    m2plus_receipt = {
        "test": "verify_frozen_a_gate_m2plus",
        "passed": True,
        "timestamp_utc": receipt["timestamp_utc"],
        "device": receipt["device"],
        "a_checkpoint": receipt["a_checkpoint"],
        "a_checkpoint_group": receipt["a_checkpoint_group"],
        "a_checkpoint_seed": receipt["a_checkpoint_seed"],
        "cloud_haze_v2_sha256": cloud_sha,
        "cloud_haze_v2_hash_ok": True,
        "modes": {"multiscale_plus": reports["multiscale_plus"]},
    }
    (WORK / "verify_frozen_a_gate_m2plus.json").write_text(
        json.dumps(m2plus_receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
