"""Step 2C loss unit tests (TDD gate).

Tests:
  1. V=0 zero gradient isolation (all groups; logits on invalid pixels cannot move loss/grad),
     plus an explicit single-group probe showing V==1 gradients are non-zero.
  2. Teacher stop-gradient / detach effectiveness (P-CAC, VF-CAC, M-CAC, Mask-CE)
  3. Pixel-weight value ranges: M-CAC/Mask-CE in [w0, 1]; P-CAC in [0, 1];
     VF-CAC cloud factor in [w0, 1], confidence factor in [0, 1], product in [0, 1]
  4. Mask-CE reuses M-CAC w_i / V / denominator / eta / ce_clean / ce_cloud exactly;
     only the auxiliary term differs (KL -> CE)
  5. Warm-up eta(e) is exactly 0.5 / 1.0 / 1.0 at epochs 1 / 2 / 3 (warmup_epochs=2.0)
  6. Fixed 10-bin per-class effective-weight histogram agrees with the weight vector
  7. Refactor equivalence against the frozen v72_losses reference module (<= 1e-9)

Run: python v72_losses_2c_tests.py --output step2c_unit_tests.json
Exit code 0 only if every test passes.
"""
import argparse
import bisect
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from v72_losses import (
    DEFAULT_EPS,
    KL_WEIGHT_BASE_W0,
    WEIGHT_HIST_BINS,
    WEIGHT_HIST_NBINS,
    compute_pixel_weights,
    compute_v72_loss,
    kl_rampup_eta,
    verify_invalid_pixel_isolation,
)
import v72_losses_ref as ref

AUX_GROUPS = ("CAC", "U-CAC", "M-CAC", "P-CAC", "VF-CAC", "Mask-CE")
DUAL_GROUPS = ("DualSup",) + AUX_GROUPS
W0 = float(KL_WEIGHT_BASE_W0)


def fixture(seed=20261113, b=2, c=8, h=16, w=16):
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 9, (b, h, w), generator=gen, dtype=torch.long)
    raw[0, 0, :4] = 1
    raw[0, 1, :4] = 2
    raw[0, 2, :4] = 3
    raw[0, 3, :4] = 0
    has_obs = torch.ones((b, h, w), dtype=torch.bool)
    has_obs[:, 12:, 12:] = False
    valid = (raw != 0) & has_obs
    target = torch.where(raw == 0, torch.full_like(raw, -1), raw - 1)
    soft = torch.rand((b, 4, h, w), generator=gen, dtype=torch.float32)
    soft[:, :, 0, 0] = 0.0
    soft[:, :, 0, 1] = 1.0
    clean = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32)
    cloud = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32)
    return {"raw": raw, "valid": valid, "target": target, "soft": soft,
            "clean": clean, "cloud": cloud}


def teacher_and_weights(group, fx):
    v = fx["valid"]
    c_num = fx["clean"].shape[1]
    clean_v = fx["clean"].float().movedim(1, -1)[v]
    with torch.no_grad():
        p_clean = F.log_softmax(clean_v.detach(), dim=-1).exp()
    y_safe = fx["target"][v].long().clamp(0, c_num - 1)
    m_max = fx["soft"].float().amax(dim=1)[v]
    w = compute_pixel_weights(group, p_clean, y_safe, m_max, w0=W0)
    return w, p_clean, y_safe, m_max


def test_v0_zero_gradient():
    """§3.1(4): V==0 logits cannot move loss, denominator, metrics or gradient (exact 0.0)."""
    report = verify_invalid_pixel_isolation()
    assert report["all_passed"], f"isolation failed: {report}"
    details = {}
    for group, row in report["groups"].items():
        assert row["delta_loss"] == 0.0, (group, row)
        assert row["delta_aux_denom"] == 0.0, (group, row)
        assert row["delta_forest_macro_f1"] == 0.0, (group, row)
        assert row["delta_miou"] == 0.0, (group, row)
        assert row["max_grad_clean_invalid"] == 0.0, (group, row)
        assert row["max_grad_cloud_invalid"] == 0.0, (group, row)
        details[group] = {k: row[k] for k in ("delta_loss", "delta_aux_denom",
                                              "max_grad_clean_invalid", "max_grad_cloud_invalid")}

    # Independent re-check: an explicit gradient probe on a single group must be
    # exactly zero on V==0 and non-zero on V==1, so the check cannot pass trivially.
    fx = fixture()
    v = fx["valid"]
    inv = ~v
    lc = fx["clean"].clone().requires_grad_(True)
    lk = fx["cloud"].clone().requires_grad_(True)
    r = compute_v72_loss("M-CAC", lc, fx["target"], v,
                         logits_cloud=lk, soft_cloud_mask=fx["soft"], epoch_progress=2.0)
    r.total.backward()
    expand_inv = inv[:, None, :, :].expand_as(lc)
    expand_val = v[:, None, :, :].expand_as(lc)
    assert float(lc.grad[expand_inv].abs().max().item()) == 0.0, "clean V==0 gradient is non-zero"
    assert float(lk.grad[expand_inv].abs().max().item()) == 0.0, "cloud V==0 gradient is non-zero"
    assert float(lc.grad[expand_val].abs().max().item()) > 0.0, "clean V==1 gradient vanished"
    assert float(lk.grad[expand_val].abs().max().item()) > 0.0, "cloud V==1 gradient vanished"
    details["_explicit_probe"] = {
        "grad_clean_v0_max": float(lc.grad[expand_inv].abs().max().item()),
        "grad_cloud_v0_max": float(lk.grad[expand_inv].abs().max().item()),
        "grad_clean_v1_max": float(lc.grad[expand_val].abs().max().item()),
        "grad_cloud_v1_max": float(lk.grad[expand_val].abs().max().item()),
    }
    return details


def test_teacher_detach():
    report = verify_invalid_pixel_isolation(groups=("A", "DualSup") + AUX_GROUPS)
    details = {}
    for group in AUX_GROUPS:
        err = report["groups"][group]["teacher_stopgrad_max_err"]
        assert err <= 1e-7, f"{group}: teacher stop-gradient error {err}"
        w, p_clean, _, _ = teacher_and_weights(group, fixture())
        assert not w.requires_grad and w.grad_fn is None, f"{group}: weight carries gradient"
        if group in ("P-CAC", "VF-CAC"):
            w1, p1, y1, m1 = teacher_and_weights(group, fixture(seed=7))
            p2 = p1 + 0.05
            w2 = compute_pixel_weights(group, p2, y1, m1, w0=W0)
            assert not torch.equal(w1, w2), f"{group}: weights ignore teacher probability values"
        details[group] = {"teacher_stopgrad_max_err": err, "weight_requires_grad": bool(w.requires_grad)}
    return details


def test_weight_bounds():
    fx = fixture()
    details = {}
    for group in AUX_GROUPS:
        w, p_clean, y_safe, m_max = teacher_and_weights(group, fx)
        assert torch.isfinite(w).all(), f"{group}: non-finite weights"
        lo, hi = float(w.min()), float(w.max())
        if group in ("CAC", "U-CAC"):
            assert torch.allclose(w, torch.ones_like(w)), f"{group}: uniform weight expected"
        elif group in ("M-CAC", "Mask-CE"):
            expected = W0 + (1.0 - W0) * m_max
            assert torch.allclose(w, expected, atol=1e-7), f"{group}: formula mismatch"
            assert lo >= W0 - 1e-6 and hi <= 1.0 + 1e-6, f"{group}: range [{lo}, {hi}]"
            assert abs(float(w[m_max == 0.0].min()) - W0) <= 1e-6, f"{group}: m=0 should give w0"
            assert abs(float(w[m_max == 1.0].max()) - 1.0) <= 1e-6, f"{group}: m=1 should give 1"
        elif group == "P-CAC":
            expected = p_clean.gather(1, y_safe[:, None])[:, 0]
            assert torch.allclose(w, expected, atol=1e-7), "P-CAC: not the true-class teacher probability"
            assert lo >= 0.0 and hi <= 1.0 + 1e-6, f"P-CAC: range [{lo}, {hi}]"
        elif group == "VF-CAC":
            cloud = W0 + (1.0 - W0) * m_max
            conf = p_clean.gather(1, y_safe[:, None])[:, 0]
            assert torch.allclose(w, cloud * conf, atol=1e-7), "VF-CAC: product mismatch"
            assert float(cloud.min()) >= W0 - 1e-6 and float(cloud.max()) <= 1.0 + 1e-6
            assert float(conf.min()) >= 0.0 and float(conf.max()) <= 1.0 + 1e-6
            assert lo >= 0.0 and hi <= 1.0 + 1e-6, f"VF-CAC: range [{lo}, {hi}]"
        details[group] = {"min": lo, "max": hi, "count": int(w.numel())}
    for group in ("M-CAC", "VF-CAC", "Mask-CE"):
        _, p_any, y_any, _ = teacher_and_weights("P-CAC", fixture())
        try:
            compute_pixel_weights(group, p_any, y_any, None, w0=W0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{group}: missing soft cloud mask must raise")
    return details


def test_mask_ce_reuses_m_cac():
    """Mask-CE must reuse M-CAC's w_i, V, denominator, eta and both base CEs bit-for-bit.

    Only the auxiliary term differs (KL -> CE). We assert every shared quantity
    exactly (not approximately) and then re-derive each one from first principles.
    """
    fx = fixture()
    kwargs = dict(logits_cloud=fx["cloud"], soft_cloud_mask=fx["soft"],
                  epoch_progress=1.37, warmup_epochs=2.0)
    m = compute_v72_loss("M-CAC", fx["clean"], fx["target"], fx["valid"], **kwargs)
    mask = compute_v72_loss("Mask-CE", fx["clean"], fx["target"], fx["valid"], **kwargs)

    # (a) pixel weight w_i and mask V are identical
    w_m, p_clean, y_safe, m_max = teacher_and_weights("M-CAC", fx)
    w_mask = teacher_and_weights("Mask-CE", fx)[0]
    assert torch.equal(w_m, w_mask), "M-CAC and Mask-CE pixel weights differ"
    assert torch.equal(m_max, fx["soft"].float().amax(dim=1)[fx["valid"]]), "mask V differs from M_max"
    assert w_m.shape[0] == int(fx["valid"].sum().item()), "weight vector is not V-only"

    # (b) denominator is sum_i V_i w_i + eps. The eps term is below float32
    #     resolution at this magnitude, so compare with a relative tolerance.
    expected_denom = float(w_m.sum().item()) + DEFAULT_EPS
    assert m.aux_denom == mask.aux_denom, "Mask-CE denominator differs from M-CAC"
    assert abs(m.aux_denom - expected_denom) <= 1e-6 * max(1.0, expected_denom), \
        (m.aux_denom, expected_denom)

    # (c) warm-up eta is identical
    assert m.eta == mask.eta, "Mask-CE eta differs from M-CAC"
    assert abs(m.eta - 1.37 / 2.0) <= 1e-12, m.eta

    # (d) both base cross-entropies are identical
    assert m.ce_clean == mask.ce_clean, (m.ce_clean, mask.ce_clean)
    assert m.ce_cloud == mask.ce_cloud, (m.ce_cloud, mask.ce_cloud)

    # (e) per-class statistics are identical
    assert m.per_class_mean_weight == mask.per_class_mean_weight, "Mask-CE per-class weights differ"
    assert m.per_class_weight_hist == mask.per_class_weight_hist, "Mask-CE per-class histograms differ"

    # (f) only the auxiliary term differs, and it differs exactly by eta * (KL - CE)
    assert abs(m.aux_term - mask.aux_term) > 1e-4, "Mask-CE auxiliary term unexpectedly equals KL"
    assert abs((m.total - mask.total).item() - m.eta * (m.aux_term - mask.aux_term)) <= 1e-6
    return {"aux_denom": m.aux_denom, "expected_denom": expected_denom, "eta": m.eta,
            "ce_clean": m.ce_clean, "ce_cloud": m.ce_cloud,
            "aux_kl": m.aux_term, "aux_ce": mask.aux_term,
            "weight_min": float(w_m.min()), "weight_max": float(w_m.max())}


def test_refactor_equivalence():
    fx = fixture()
    details = {}
    for group in ("A", "G", "DualSup") + AUX_GROUPS:
        kwargs = dict(logits_cloud=fx["cloud"] if group in DUAL_GROUPS else None,
                      soft_cloud_mask=fx["soft"] if group in AUX_GROUPS else None,
                      epoch_progress=1.37, warmup_epochs=2.0)
        new = compute_v72_loss(group, fx["clean"], fx["target"], fx["valid"], **kwargs)
        old = ref.compute_v72_loss(group, fx["clean"], fx["target"], fx["valid"], **kwargs)
        for field in ("ce_clean", "ce_cloud", "aux_term", "aux_denom", "eta"):
            assert abs(getattr(new, field) - getattr(old, field)) <= 1e-9, (group, field,
                                                                           getattr(new, field), getattr(old, field))
        assert abs(new.total.item() - old.total.item()) <= 1e-9, (group, "total")
        assert new.valid_pixels == old.valid_pixels, (group, "valid_pixels")
        assert new.per_class_mean_weight == old.per_class_mean_weight, (group, "per_class_mean_weight")
        details[group] = {"total": new.total.item(), "aux": new.aux_term}
    return details


def test_weight_stats_support():
    from v72_losses import (
        LossBreakdown,
        merge_per_class_weight_stats,
        summarize_per_class_weight_hist,
        summarize_per_class_weight_stats,
    )
    fx = fixture()
    kwargs = dict(logits_cloud=fx["cloud"], soft_cloud_mask=fx["soft"],
                  epoch_progress=1.37, warmup_epochs=2.0)
    details = {}
    for group in AUX_GROUPS:
        r = compute_v72_loss(group, fx["clean"], fx["target"], fx["valid"], **kwargs)
        assert r.per_class_weight_sum is not None, f"{group}: missing per-class weight sums"
        assert r.per_class_count is not None, f"{group}: missing per-class counts"
        for cls, mean in r.per_class_mean_weight.items():
            if mean is None:
                assert r.per_class_count.get(cls, 0) == 0
            else:
                assert r.per_class_count[cls] > 0
                assert abs(r.per_class_weight_sum[cls] / r.per_class_count[cls] - mean) <= 1e-6
        details[group] = {str(k): v for k, v in r.per_class_mean_weight.items()}
    acc = merge_per_class_weight_stats({}, LossBreakdown(
        total=torch.tensor(0.0), ce_clean=0.0, ce_cloud=0.0, aux_term=0.0, aux_denom=0.0,
        eta=0.0, valid_pixels=0, per_class_weight_sum={1: 2.0}, per_class_count={1: 2},
        per_class_weight_hist={1: [0, 0, 0, 0, 0, 0, 0, 0, 0, 2]}))
    acc = merge_per_class_weight_stats(acc, LossBreakdown(
        total=torch.tensor(0.0), ce_clean=0.0, ce_cloud=0.0, aux_term=0.0, aux_denom=0.0,
        eta=0.0, valid_pixels=0, per_class_weight_sum={1: 3.0}, per_class_count={1: 1},
        per_class_weight_hist={1: [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]}))
    summary = summarize_per_class_weight_stats(acc)
    assert abs(summary[1] - 5.0 / 3.0) <= 1e-9, summary
    # A class absent from the epoch must still appear, as None, so that history
    # always carries all 8 classes for the driver's schema check.
    assert sorted(summary) == list(range(8)), sorted(summary)
    assert summary[0] is None and summary[1] is not None
    hist_all = summarize_per_class_weight_hist(acc)
    assert sorted(hist_all) == list(range(8)), sorted(hist_all)
    assert hist_all[0] == [0] * 10 and sum(hist_all[1]) == 3
    return {"stats": details, "merged_class1": summary[1], "classes": sorted(summary)}


def test_eta_rampup():
    """eta(e) with warmup_epochs=2.0 must be exactly 0.5 / 1.0 / 1.0 at epochs 1 / 2 / 3."""
    expected = {1: 0.5, 2: 1.0, 3: 1.0}
    observed = {}
    for epoch, want in expected.items():
        eta = kl_rampup_eta(float(epoch), warmup_epochs=2.0)
        assert eta == want, f"eta({epoch}) = {eta}, expected exactly {want}"
        observed[epoch] = eta
    # The same values must be carried into the loss object and be epoch-exact.
    fx = fixture()
    for epoch, want in expected.items():
        bd = compute_v72_loss("M-CAC", fx["clean"], fx["target"], fx["valid"],
                              logits_cloud=fx["cloud"], soft_cloud_mask=fx["soft"],
                              epoch_progress=float(epoch), warmup_epochs=2.0)
        assert bd.eta == want, (epoch, bd.eta)
    # Boundary behaviour of the piecewise-linear ramp.
    assert kl_rampup_eta(0.0, warmup_epochs=2.0) == 0.0
    assert kl_rampup_eta(1.5, warmup_epochs=2.0) == 0.75
    assert kl_rampup_eta(4.0, warmup_epochs=2.0) == 1.0
    assert kl_rampup_eta(1.0, warmup_epochs=0.0) == 1.0
    return {"epochs": observed, "warmup_epochs": 2.0}


def test_weight_histogram():
    """The 10-bin per-class histogram must agree with the exact weight vector."""
    fx = fixture()
    kwargs = dict(logits_cloud=fx["cloud"], soft_cloud_mask=fx["soft"],
                  epoch_progress=1.37, warmup_epochs=2.0)
    assert list(WEIGHT_HIST_BINS) == [round(0.1 * i, 1) for i in range(11)]
    assert WEIGHT_HIST_NBINS == 10
    details = {}
    for group in AUX_GROUPS:
        bd = compute_v72_loss(group, fx["clean"], fx["target"], fx["valid"], **kwargs)
        w = teacher_and_weights(group, fx)[0]
        y_safe = fx["target"][fx["valid"]].long()
        assert bd.per_class_weight_hist is not None and bd.hist_bins == list(WEIGHT_HIST_BINS)
        for cls in range(8):
            counts = bd.per_class_weight_hist[cls]
            assert len(counts) == WEIGHT_HIST_NBINS, (group, cls, len(counts))
            assert sum(counts) == int((y_safe == cls).sum().item()), (group, cls, "hist total")
            # Recompute the counts independently in pure Python (bisect mirrors
            # numpy's half-open bins, with the last bin closed).
            expected = [0] * WEIGHT_HIST_NBINS
            edges = [float(x) for x in WEIGHT_HIST_BINS]
            for value in w[(y_safe == cls)].tolist():
                idx = min(max(bisect.bisect_right(edges, float(value)) - 1, 0), WEIGHT_HIST_NBINS - 1)
                expected[idx] += 1
            assert counts == expected, (group, cls, counts, expected)
        details[group] = {"class1_hist": bd.per_class_weight_hist[1]}
    return details


TESTS = (
    ("V0_zero_gradient", test_v0_zero_gradient),
    ("teacher_detach", test_teacher_detach),
    ("weight_bounds", test_weight_bounds),
    ("mask_ce_reuses_m_cac", test_mask_ce_reuses_m_cac),
    ("eta_rampup", test_eta_rampup),
    ("weight_histogram", test_weight_histogram),
    ("refactor_equivalence", test_refactor_equivalence),
    ("weight_stats_support", test_weight_stats_support),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"all_passed": True, "w0": W0, "tests": {}}
    for name, fn in TESTS:
        try:
            details = fn()
        except Exception as exc:  # noqa: BLE001 - test harness reports every failure
            report["all_passed"] = False
            report["tests"][name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            report["tests"][name] = {"passed": True, "details": details}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
    raise SystemExit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
