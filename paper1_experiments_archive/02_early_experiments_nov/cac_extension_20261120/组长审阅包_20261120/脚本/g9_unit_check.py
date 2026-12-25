"""G9 numerical checks on the server runtime (no pytest dependency).

Covers: hand-calculated KL, shared mask/unknown exclusion, all-ignore refusal,
KL gradient isolation, shared-trunk gradient equality with a cloud-only
forward, HxW invariance, CE reference equivalence, and weighted-total identity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN_ROOT = Path("/root/autodl-tmp/paper1_forty_unet/cac_20261120/training_cac_v1")
sys.path.insert(0, str(TRAIN_ROOT))

import cac  # noqa: E402
import model  # noqa: E402
from forty_adapter import IGNORE_INDEX, encode_labels  # noqa: E402


def hand_kl(clean, cloud, valid, temperature=1.0):
    p = torch.softmax(clean / temperature, dim=1).detach().numpy()
    q = torch.log_softmax(cloud / temperature, dim=1).detach().numpy()
    kl = (p * (np.log(np.maximum(p, 1e-30)) - q)).sum(axis=1)
    return float(kl[valid.numpy()].mean())


def main() -> int:
    checks = []

    def record(name, ok, detail):
        checks.append({"id": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    torch.manual_seed(7)
    clean, cloud = torch.randn(2, 8, 5, 5), torch.randn(2, 8, 5, 5)
    got = cac.per_pixel_kl(clean, cloud).mean()
    want = hand_kl(clean, cloud, torch.ones(2, 5, 5, dtype=torch.bool))
    record("hand_kl", abs(float(got) - want) < 1e-6, f"impl={float(got):.10f} hand={want:.10f}")

    target = torch.randint(0, 8, (1, 6, 6))
    target[0, 0, 0] = IGNORE_INDEX
    target[0, 2:4, 2:5] = IGNORE_INDEX
    valid = target != IGNORE_INDEX
    c1, q1 = torch.randn(1, 8, 6, 6), torch.randn(1, 8, 6, 6)
    masked = cac.masked_mean(cac.per_pixel_kl(c1, q1), valid)
    ref = hand_kl(c1, q1, valid)
    record("mask_unknown_excluded", abs(float(masked) - ref) < 1e-6, f"{float(masked):.10f} vs {ref:.10f}")

    try:
        cac.cac_losses(torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4),
                       torch.full((1, 4, 4), IGNORE_INDEX))
    except ValueError as exc:
        record("all_ignore_refused", True, str(exc))
    else:
        record("all_ignore_refused", False, "returned a value")

    clean_g = torch.randn(1, 8, 4, 4, requires_grad=True)
    cloud_g = torch.randn(1, 8, 4, 4, requires_grad=True)
    kl = cac.per_pixel_kl(clean_g, cloud_g).mean()
    g_clean, g_cloud = torch.autograd.grad(kl, [clean_g, cloud_g], allow_unused=True)
    isolation = (g_clean is None or torch.count_nonzero(g_clean) == 0) and g_cloud is not None \
        and bool(torch.isfinite(g_cloud).all()) and torch.count_nonzero(g_cloud) > 0
    record("kl_gradient_isolation", isolation,
           f"clean_grad={'None' if g_clean is None else int(torch.count_nonzero(g_clean))}, "
           f"cloud_nonzero={None if g_cloud is None else int(torch.count_nonzero(g_cloud))}")

    torch.manual_seed(17)
    net = model.build("CAC", base_channels=4)
    x1, x2 = torch.randn(2, 40, 16, 16), torch.randn(2, 40, 16, 16)
    logits1, logits2 = net(x1), net(x2)
    loss = cac.per_pixel_kl(logits1, logits2).mean()
    grads = torch.autograd.grad(loss, list(net.parameters()), allow_unused=True)
    with torch.no_grad():
        detached = net(x1)
    logits2b = net(x2)
    loss2 = cac.per_pixel_kl(detached, logits2b).mean()
    grads2 = torch.autograd.grad(loss2, list(net.parameters()), allow_unused=True)
    equal = all((a is None and b is None) or (a is not None and b is not None and torch.allclose(a, b, atol=1e-7))
                for a, b in zip(grads, grads2))
    nonzero = any(g is not None and torch.count_nonzero(g) > 0 for g in grads)
    record("shared_trunk_cloud_path_gradient", equal and nonzero,
           f"equal_to_cloud_only={equal}, nonfinite={[bool(torch.isfinite(g).all()) for g in grads if g is not None].count(False)}")

    c3, q3 = torch.randn(1, 8, 6, 6), torch.randn(1, 8, 6, 6)
    t3 = torch.ones(1, 6, 6, dtype=torch.bool)
    one = cac.masked_mean(cac.per_pixel_kl(c3, q3), t3)
    c4, q4 = torch.cat([c3, c3], -1), torch.cat([q3, q3], -1)
    t4 = torch.cat([t3, t3], -1)
    two = cac.masked_mean(cac.per_pixel_kl(c4, q4), t4)
    record("hxw_invariance", abs(float(one) - float(two)) < 1e-6, f"{float(one):.10f} vs {float(two):.10f}")

    logits = torch.randn(2, 8, 4, 4)
    labels = encode_labels(torch.randint(0, 9, (2, 4, 4)))
    mask = labels != IGNORE_INDEX
    ce = cac.masked_cross_entropy(logits, labels, mask)
    ref_ce = torch.nn.functional.cross_entropy(logits.movedim(1, -1)[mask], labels[mask])
    record("ce_reference", torch.allclose(ce, ref_ce, atol=1e-6), f"{float(ce):.10f} vs {float(ref_ce):.10f}")

    parts = cac.cac_losses(logits, logits + 0.1, labels, alpha=0.5, lam=2.0)
    total = parts["loss_clean"] + 0.5 * parts["loss_cloud"] + 2.0 * parts["loss_kl"]
    record("weighted_total", torch.allclose(parts["loss_total"], total, atol=1e-6),
           f"{float(parts['loss_total']):.10f} vs {float(total):.10f}")

    result = {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
              "checks": checks, "fail_count": sum(c["status"] == "FAIL" for c in checks),
              "torch": str(torch.__version__), "python": sys.version.split()[0]}
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/g9_unit_check.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "fail_count": result["fail_count"]}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
