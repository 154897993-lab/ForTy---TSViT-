"""Unit tests for the CAC dual-view loss and group wiring.

Run with the codex conda environment from the CAC work directory:
    python -m pytest tests -q
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

import cac  # noqa: E402
import model  # noqa: E402
import train as trainer  # noqa: E402
from forty_adapter import IGNORE_INDEX, encode_labels  # noqa: E402


def numpy_kl(clean, cloud, target, valid, temperature=1.0):
    p = torch.softmax(clean / temperature, dim=1).detach().numpy()
    q = torch.log_softmax(cloud / temperature, dim=1).detach().numpy()
    logp = np.log(np.maximum(p, 1e-30))
    kl = (p * (logp - q)).sum(axis=1)
    mask = valid.numpy()
    return float(kl[mask].mean())


def test_per_pixel_kl_matches_hand_calculation():
    torch.manual_seed(7)
    clean = torch.randn(2, 8, 5, 5)
    cloud = torch.randn(2, 8, 5, 5)
    got = cac.per_pixel_kl(clean, cloud)
    want = torch.tensor(numpy_kl(clean, cloud, None, torch.ones(2, 5, 5, dtype=torch.bool)))
    assert got.shape == (2, 5, 5)
    assert torch.allclose(got.mean(), want, atol=1e-6)


def test_kl_mask_excludes_unknown_and_uses_valid_pixels_only():
    torch.manual_seed(11)
    clean = torch.randn(1, 8, 6, 6)
    cloud = torch.randn(1, 8, 6, 6)
    target = torch.randint(0, 8, (1, 6, 6))
    target[0, 0, 0] = IGNORE_INDEX
    target[0, 2:4, 2:5] = IGNORE_INDEX
    valid = target != IGNORE_INDEX
    kl = cac.per_pixel_kl(clean, cloud)
    got = cac.masked_mean(kl, valid)
    want = torch.tensor(numpy_kl(clean, cloud, target, valid))
    assert torch.allclose(got, want, atol=1e-6)
    # A different size must not change the per-pixel mean.
    clean2 = torch.cat([clean, clean], dim=-1)
    cloud2 = torch.cat([cloud, cloud], dim=-1)
    valid2 = torch.cat([valid, valid], dim=-1)
    got2 = cac.masked_mean(cac.per_pixel_kl(clean2, cloud2), valid2)
    assert torch.allclose(got, got2, atol=1e-6)


def test_all_ignore_batch_is_refused_not_silently_zero():
    clean = torch.randn(1, 8, 4, 4)
    cloud = torch.randn(1, 8, 4, 4)
    target = torch.full((1, 4, 4), IGNORE_INDEX)
    with pytest.raises(ValueError):
        cac.cac_losses(clean, cloud, target)
    with pytest.raises(ValueError):
        cac.masked_mean(clean[:, 0], target != IGNORE_INDEX)


def test_kl_gradient_flows_only_through_cloud_logits():
    torch.manual_seed(13)
    clean = torch.randn(1, 8, 4, 4, requires_grad=True)
    cloud = torch.randn(1, 8, 4, 4, requires_grad=True)
    kl = cac.per_pixel_kl(clean, cloud).mean()
    grad_clean, grad_cloud = torch.autograd.grad(kl, [clean, cloud], allow_unused=True)
    assert grad_clean is None or torch.count_nonzero(grad_clean) == 0
    assert grad_cloud is not None and torch.isfinite(grad_cloud).all()
    assert torch.count_nonzero(grad_cloud) > 0


def test_kl_gradient_matches_cloud_only_forward_on_shared_trunk():
    torch.manual_seed(17)
    net = model.build("CAC", base_channels=4)
    x_clean = torch.randn(2, 40, 16, 16)
    x_cloud = torch.randn(2, 40, 16, 16)
    logits_clean = net(x_clean)
    logits_cloud = net(x_cloud)
    kl = cac.per_pixel_kl(logits_clean, logits_cloud).mean()
    grads = torch.autograd.grad(kl, list(net.parameters()), allow_unused=True)
    norms = [float(g.norm()) for g in grads if g is not None]
    assert norms and max(norms) > 0

    with torch.no_grad():
        detached_clean = net(x_clean)
    cloud_only = net(x_cloud)
    kl2 = cac.per_pixel_kl(detached_clean, cloud_only).mean()
    grads2 = torch.autograd.grad(kl2, list(net.parameters()), allow_unused=True)
    for left, right in zip(grads, grads2):
        if left is None or right is None:
            assert left is None and right is None
        else:
            assert torch.allclose(left, right, atol=1e-7)


def test_total_loss_is_weighted_sum_and_alpha_lambda_change_scale():
    torch.manual_seed(19)
    clean = torch.randn(1, 8, 5, 5)
    cloud = torch.randn(1, 8, 5, 5)
    target = torch.randint(0, 8, (1, 5, 5))
    base = cac.cac_losses(clean, cloud, target, alpha=1.0, lam=1.0)
    scaled = cac.cac_losses(clean, cloud, target, alpha=0.5, lam=2.0)
    assert torch.allclose(base["loss_clean"], scaled["loss_clean"])
    assert torch.allclose(scaled["loss_total"],
                          scaled["loss_clean"] + 0.5 * scaled["loss_cloud"] + 2.0 * scaled["loss_kl"],
                          atol=1e-6)


def test_masked_ce_matches_reference_formula():
    torch.manual_seed(23)
    logits = torch.randn(2, 8, 4, 4)
    target = encode_labels(torch.randint(0, 9, (2, 4, 4)))
    valid = target != IGNORE_INDEX
    got = cac.masked_cross_entropy(logits, target, valid)
    flat = logits.movedim(1, -1)[valid]
    ref = F.cross_entropy(flat, target[valid], reduction="mean")
    assert torch.allclose(got, ref, atol=1e-6)


def test_cac_group_builds_same_trunk_as_a_and_has_no_refinement():
    a = model.build("A", base_channels=4)
    g = model.build("CAC", base_channels=4)
    assert g.refinement is None
    assert model.delivery_group("CAC") == "CAC"
    assert model.training_variant("CAC") == "additive"
    assert model.GROUPS["CAC"][0] == "cac"
    assert a.parameter_counts()["trunk"] == g.parameter_counts()["trunk"]


def _cac_protocol():
    return {
        "cac": {
            "alpha": 1.0,
            "lambda": 1.0,
            "temperature": 1.0,
            "seg_loss": "masked_cross_entropy",
            "kl_direction": "KL(sg(p_clean)||p_cloud)",
            "kl_mask": "valid_label_mask_shared_with_both_segmentation_terms",
            "kl_reduction": "mean_over_valid_pixels",
            "all_ignore_policy": "audit_only_skip_backward_optimizer_bn",
            "forward_order": ["clean", "cloud"],
            "clean_view": "original",
            "cloud_view": "frozen_independent_additive_probability_1.0",
        },
        "clouds": {"settings": {"probability": 1.0, "variant": "additive"}},
    }


def test_validate_cac_config_accepts_fixed_block_and_rejects_drift():
    cfg = _cac_protocol()
    trainer.validate_cac_config(cfg)
    bad = copy.deepcopy(cfg)
    bad["clouds"]["settings"]["probability"] = 0.3
    with pytest.raises(ValueError):
        trainer.validate_cac_config(bad)
    bad = copy.deepcopy(cfg)
    bad["cac"]["kl_mask"] = "optical_valid_mask"
    with pytest.raises(ValueError):
        trainer.validate_cac_config(bad)
    bad = copy.deepcopy(cfg)
    bad["cac"]["all_ignore_policy"] = "skip_after_backward"
    with pytest.raises(ValueError):
        trainer.validate_cac_config(bad)
