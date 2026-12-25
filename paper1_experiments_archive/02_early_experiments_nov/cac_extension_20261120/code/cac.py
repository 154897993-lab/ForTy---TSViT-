"""CAC loss: clean + cloud dual-view supervision with a stop-gradient KL.

Fixed by the CAC execution plan (2026-11-20, section 2.1):

    L = Lseg(clean) + alpha * Lseg(cloud) + lambda * KL(sg(p_clean) || p_cloud)

* Both segmentation terms are the original token-level masked cross entropy.
* KL is summed over the eight classes per pixel, then averaged over the shared
  valid-label mask (target != IGNORE_INDEX).  No cloud-region weighting and no
  optical-validity mask is added here.
* KL receives log-softmax from the cloud view and a detached clean softmax, so
  the gradient of the KL term flows only through the cloud logits.
* A batch with no valid pixel is handled by the caller (audit only, no
  backward/optimizer/BatchNorm update); this module refuses a zero-pixel mean
  instead of returning a silent zero.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from forty_adapter import IGNORE_INDEX

CAC_LOSS_VERSION = "cac-dual-view-kl-v1.0"

# Terms recorded by the trainer; string keys are part of the audit schema.
TERMS = ("loss_clean", "loss_cloud", "loss_kl", "loss_total")


def valid_label_mask(target: torch.Tensor) -> torch.Tensor:
    """Shared mask for both segmentation terms and the KL term."""
    return target != IGNORE_INDEX


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Original masked CE: logsumexp - logit(label), mean over valid pixels.

    ``logits`` is [B, C, H, W] in class-major order and ``target`` is [B, H, W]
    with IGNORE_INDEX for unknown.  The arithmetic is identical to the frozen
    clean trainer so the CAC clean term is the historical loss.
    """
    if logits.ndim != 4 or target.shape != (logits.shape[0], *logits.shape[-2:]):
        raise ValueError("Unexpected logits/target shape")
    if valid.shape != target.shape or valid.dtype != torch.bool:
        raise ValueError("valid mask must be a boolean [B,H,W] tensor")
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No valid pixels for segmentation loss")
    scores = logits.movedim(1, -1)[valid]
    labels = target[valid]
    return (torch.logsumexp(scores, dim=1) - scores.gather(1, labels[:, None])[:, 0]).mean()


def per_pixel_kl(logits_clean: torch.Tensor, logits_cloud: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Per-pixel KL( sg(p_clean) || p_cloud ), summed over classes.

    The clean distribution is fully detached: neither its softmax nor its
    log-softmax carries gradient.  ``temperature`` scales both logits before
    softmax; the frozen CAC protocol uses T=1.
    """
    if logits_clean.shape != logits_cloud.shape or logits_clean.ndim != 4:
        raise ValueError("Clean/cloud logits must share the [B,C,H,W] shape")
    if not isinstance(temperature, (int, float)) or not 0.0 < float(temperature):
        raise ValueError("temperature must be a positive number")
    scaled_clean = logits_clean / float(temperature)
    scaled_cloud = logits_cloud / float(temperature)
    logp_clean = F.log_softmax(scaled_clean, dim=1)
    logp_cloud = F.log_softmax(scaled_cloud, dim=1)
    p_clean = logp_clean.detach().exp()
    return (p_clean * (logp_clean.detach() - logp_cloud)).sum(dim=1)


def masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of a [B,H,W] map over the shared valid-label mask."""
    if values.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError("values and valid mask must share the [B,H,W] shape")
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No valid pixels for masked mean")
    return values[valid].mean()


def cac_losses(
    logits_clean: torch.Tensor,
    logits_cloud: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 1.0,
    lam: float = 1.0,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Return the three live components and their weighted sum.

    ``target`` must be the encoded target (raw 1..8 -> 0..7, unknown -> -1).
    The caller owns backward, clipping and the optimizer step.
    """
    if not isinstance(alpha, (int, float)) or not isinstance(lam, (int, float)):
        raise ValueError("alpha/lambda must be numbers")
    valid = valid_label_mask(target)
    loss_clean = masked_cross_entropy(logits_clean, target, valid)
    loss_cloud = masked_cross_entropy(logits_cloud, target, valid)
    kl = masked_mean(per_pixel_kl(logits_clean, logits_cloud, temperature), valid)
    total = loss_clean + float(alpha) * loss_cloud + float(lam) * kl
    return {
        "loss_clean": loss_clean,
        "loss_cloud": loss_cloud,
        "loss_kl": kl,
        "loss_total": total,
        "valid_pixels": valid.sum().detach(),
    }


def cac_parts(logits_clean: torch.Tensor, logits_cloud: torch.Tensor, target: torch.Tensor, **kw) -> dict:
    """Loss components as detached floats plus the live total for backward."""
    parts = cac_losses(logits_clean, logits_cloud, target, **kw)
    return {
        "loss_clean": float(parts["loss_clean"].detach().cpu()),
        "loss_cloud": float(parts["loss_cloud"].detach().cpu()),
        "loss_kl": float(parts["loss_kl"].detach().cpu()),
        "loss_total": float(parts["loss_total"].detach().cpu()),
        "valid_pixels": int(parts["valid_pixels"].cpu()),
    }
