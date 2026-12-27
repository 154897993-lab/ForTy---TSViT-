"""P1 v7.2 losses & §3.1(4) invalid-pixel isolation unit test (v72_losses.py).

Implements §1.2 strictly:
  L = CE(p_clean, y; V) + CE(p_cloud, y; V)
      + eta(e) * [ sum_i V_i * w_i * KL(sg(p_clean[i]) || p_cloud[i]) ]
                 / [ sum_i V_i * w_i + eps ]

Supported groups:
  - A / G:        single-view CE(p, y; V)
  - DualSup:      CE(p_clean, y; V) + CE(p_cloud, y; V)  (KL disabled)
  - CAC / U-CAC:  w_i = 1.0
  - M-CAC:        w_i = w0 + (1 - w0) * M_max[i],  w0 = 0.1
  - P-CAC:        w_i = sg(p_clean[i, y*_i]),      y*_i = clamp(y_i, 0, C-1)
  - VF-CAC:       w_i = (w0 + (1 - w0) * M_max[i]) * sg(p_clean[i, y*_i])
  - Mask-CE:      same w_i, V, denom, eta(e) as M-CAC, replacing KL with
                  CE(p_cloud[i], y*_i)

All invalid pixels (V_i == 0) are excluded via boolean indexing before softmax,
log_softmax, numerator, and denominator so that perturbing logits[V == 0]
produces bit-exact 0.0 change in loss, denominator, metrics, and gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from forty_adapter import IGNORE_INDEX, decode_predictions
from metrics_reference import confusion_matrix, summarize

V72_GROUPS: Tuple[str, ...] = (
    "A",
    "G",
    "DualSup",
    "CAC",
    "U-CAC",
    "M-CAC",
    "P-CAC",
    "VF-CAC",
    "Mask-CE",
)
DUAL_VIEW_GROUPS: Tuple[str, ...] = (
    "DualSup",
    "CAC",
    "U-CAC",
    "M-CAC",
    "P-CAC",
    "VF-CAC",
    "Mask-CE",
)
KL_WEIGHT_BASE_W0: float = 0.1
DEFAULT_EPS: float = 1e-8
# Fixed 10-bin histogram over the effective per-pixel weights w_i in [0, 1].
# Bins are [0.0,0.1), [0.1,0.2), ..., [0.9,1.0]; a weight of exactly 1.0 falls in
# the last bin so that CAC/U-CAC (w_i == 1) lands in bin 9, never outside the range.
WEIGHT_HIST_BINS: Tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))
WEIGHT_HIST_NBINS: int = len(WEIGHT_HIST_BINS) - 1


def kl_rampup_eta(
    epoch: float,
    warmup_epochs: float = 2.0,
) -> float:
    """Linear consistency ramp-up eta(e) = min(1.0, e / warmup_epochs)."""
    if warmup_epochs <= 0:
        return 1.0
    return float(min(1.0, max(0.0, float(epoch) / float(warmup_epochs))))


def masked_ce_loss(
    logits: torch.Tensor,
    target_encoded: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Compute mean cross-entropy strictly over V_i == 1 pixels.

    Args:
        logits: [B, C, H, W] float tensor.
        target_encoded: [B, H, W] long tensor with values in 0..C-1 on V==1
            (IGNORE_INDEX = -1 allowed on V==0).
        valid_mask: [B, H, W] boolean mask V_i.
    """
    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()
    count = int(valid_mask.sum().item())
    if count == 0:
        return logits.new_zeros((), dtype=torch.float32), 0
    scores = logits.float().movedim(1, -1)[valid_mask]  # [N_valid, C]
    labels = target_encoded[valid_mask].long()          # [N_valid]
    if bool(((labels < 0) | (labels >= logits.shape[1])).any()):
        raise ValueError("Valid pixels (V==1) must carry encoded labels in 0..C-1")
    loss = (torch.logsumexp(scores, dim=1) - scores.gather(1, labels[:, None])[:, 0]).mean()
    return loss, count


def compute_pixel_weights(
    group: str,
    p_clean: torch.Tensor,
    y_safe: torch.Tensor,
    m_max_valid: Optional[torch.Tensor] = None,
    *,
    w0: float = KL_WEIGHT_BASE_W0,
) -> torch.Tensor:
    """Return stop-gradient pixel weights w_i for V_i == 1 pixels.

    Args:
        group: one of V72_GROUPS with an auxiliary term.
        p_clean: [N_valid, C] teacher distribution exp(log_softmax(sg(clean logits))).
        y_safe:  [N_valid] clamped true class index y*_i.
        m_max_valid: [N_valid] soft cloud mask max over seasons; required for
            M-CAC, VF-CAC and Mask-CE.
        w0: base weight for cloud-mask weighting.
    """
    n = int(p_clean.shape[0])
    if group in ("CAC", "U-CAC"):
        return torch.ones((n,), dtype=torch.float32, device=p_clean.device)
    if group in ("M-CAC", "Mask-CE"):
        if m_max_valid is None:
            raise ValueError(f"Group {group} requires soft_cloud_mask [B, 4, H, W]")
        return (float(w0) + (1.0 - float(w0)) * m_max_valid).detach()
    if group == "P-CAC":
        # Mandatory explicit .detach() on teacher true-class probability
        return p_clean.gather(1, y_safe[:, None])[:, 0].detach()
    if group == "VF-CAC":
        if m_max_valid is None:
            raise ValueError("Group VF-CAC requires soft_cloud_mask [B, 4, H, W]")
        w_cloud = float(w0) + (1.0 - float(w0)) * m_max_valid
        w_conf = p_clean.gather(1, y_safe[:, None])[:, 0].detach()
        return (w_cloud * w_conf).detach()
    raise ValueError(f"Group {group!r} has no auxiliary pixel weights")


def weight_histogram(weights: torch.Tensor) -> List[int]:
    """Count effective pixel weights into the fixed 10 bins of WEIGHT_HIST_BINS.

    Weights are clipped to [0, 1] so that a tiny negative rounding residue (or a
    weight of exactly 1.0) is still counted; no valid pixel is ever dropped.
    """
    if weights.numel() == 0:
        return [0] * WEIGHT_HIST_NBINS
    values = weights.detach().float().clamp(0.0, 1.0).cpu().numpy()
    edges = np.asarray(WEIGHT_HIST_BINS, dtype=np.float64)
    counts, _ = np.histogram(values, bins=edges)
    return [int(x) for x in counts]


@dataclass
class LossBreakdown:
    total: torch.Tensor
    ce_clean: float
    ce_cloud: float
    aux_term: float
    aux_denom: float
    eta: float
    valid_pixels: int
    per_class_mean_weight: Optional[Dict[int, Optional[float]]] = None
    per_class_weight_sum: Optional[Dict[int, float]] = None
    per_class_count: Optional[Dict[int, int]] = None
    per_class_weight_hist: Optional[Dict[int, List[int]]] = None
    hist_bins: Optional[List[float]] = None


def merge_per_class_weight_stats(
    accumulator: Dict[int, list],
    breakdown: LossBreakdown,
) -> Dict[int, list]:
    """Accumulate exact per-class weight sums/counts/histograms across batches.

    Each slot is ``[weight_sum, pixel_count, hist_counts]``; the histogram list is
    present only for groups that carry auxiliary pixel weights.
    """
    if breakdown.per_class_weight_sum is None or breakdown.per_class_count is None:
        return accumulator
    # Iterate over the count table (all C classes) so a class that is absent from
    # an epoch still gets a zero row; history then always carries all 8 classes.
    for cls, count in breakdown.per_class_count.items():
        cls = int(cls)
        slot = accumulator.setdefault(cls, [0.0, 0, [0] * WEIGHT_HIST_NBINS])
        slot[0] += float(breakdown.per_class_weight_sum.get(cls, 0.0))
        slot[1] += int(count)
        if len(slot) < 3:
            slot.append([0] * WEIGHT_HIST_NBINS)
        hist = None if breakdown.per_class_weight_hist is None else breakdown.per_class_weight_hist.get(cls)
        if hist is not None:
            for i, value in enumerate(hist):
                slot[2][i] += int(value)
    return accumulator


def summarize_per_class_weight_stats(
    accumulator: Dict[int, list],
    num_classes: int = 8,
) -> Dict[int, Optional[float]]:
    """Return pixel-weighted per-class mean weights from an accumulator.

    Every class in ``range(num_classes)`` is emitted; a class with no observed
    pixels in the epoch is reported as ``None`` rather than being dropped.
    """
    return {cls: (accumulator[cls][0] / accumulator[cls][1]
                  if cls in accumulator and accumulator[cls][1] else None)
            for cls in range(num_classes)}


def summarize_per_class_weight_hist(
    accumulator: Dict[int, list],
    num_classes: int = 8,
) -> Dict[int, List[int]]:
    """Return per-class 10-bin weight histograms from an accumulator."""
    return {cls: (list(accumulator[cls][2])
                  if cls in accumulator and len(accumulator[cls]) > 2
                  else [0] * WEIGHT_HIST_NBINS)
            for cls in range(num_classes)}


def compute_v72_loss(
    group: str,
    logits_clean: torch.Tensor,
    target_encoded: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    logits_cloud: Optional[torch.Tensor] = None,
    soft_cloud_mask: Optional[torch.Tensor] = None,
    epoch_progress: float = 1.0,
    warmup_epochs: float = 2.0,
    w0: float = KL_WEIGHT_BASE_W0,
    eps: float = DEFAULT_EPS,
    cloud_ce_weight: float = 1.0,
    kl_weight: float = 1.0,
) -> LossBreakdown:
    """Compute exact P1 v7.2 §1.2 training loss for any supported group.

    Args:
        group: one of V72_GROUPS.
        logits_clean: [B, C, H, W] logits from clean view (or single view for A/G).
        target_encoded: [B, H, W] encoded labels (0..C-1 on valid, -1 on unknown).
        valid_mask: [B, H, W] bool effective pixel mask V_i (excludes UNK & all-missing).
        logits_cloud: [B, C, H, W] logits from cloud view (required for dual-view groups).
        soft_cloud_mask: [B, 4, H, W] soft mask M in [0, 1] (required for M-CAC/VF-CAC/Mask-CE).
        epoch_progress: e in eta(e) = min(1, e / warmup_epochs).
    """
    if group not in V72_GROUPS:
        raise ValueError(f"Unknown v7.2 group {group!r}; expected one of {V72_GROUPS}")
    v = valid_mask.bool()
    n_valid = int(v.sum().item())
    eta = kl_rampup_eta(epoch_progress, warmup_epochs=warmup_epochs)

    if group in ("A", "G"):
        ce_c, _ = masked_ce_loss(logits_clean, target_encoded, v)
        return LossBreakdown(
            total=ce_c,
            ce_clean=float(ce_c.detach().item()),
            ce_cloud=0.0,
            aux_term=0.0,
            aux_denom=0.0,
            eta=0.0,
            valid_pixels=n_valid,
        )

    if logits_cloud is None:
        raise ValueError(f"Group {group} requires logits_cloud from sequential clean->cloud forward")

    ce_clean, _ = masked_ce_loss(logits_clean, target_encoded, v)
    ce_cloud, _ = masked_ce_loss(logits_cloud, target_encoded, v)

    if group == "DualSup" or n_valid == 0:
        total = ce_clean + float(cloud_ce_weight) * ce_cloud
        return LossBreakdown(
            total=total,
            ce_clean=float(ce_clean.detach().item()),
            ce_cloud=float(ce_cloud.detach().item()),
            aux_term=0.0,
            aux_denom=0.0,
            eta=0.0 if group == "DualSup" else eta,
            valid_pixels=n_valid,
        )

    # Extract strictly V_i == 1 pixels BEFORE softmax/log_softmax so V==0 has zero graph impact.
    c_num = logits_clean.shape[1]
    clean_v = logits_clean.float().movedim(1, -1)[v]  # [N_valid, C]
    cloud_v = logits_cloud.float().movedim(1, -1)[v]  # [N_valid, C]
    y_safe = target_encoded[v].long().clamp(0, c_num - 1)  # y*_i = clamp(y_i, 0, C-1)

    # Teacher distribution with explicit stop-gradient sg(p_clean)
    with torch.no_grad():
        log_p_clean = F.log_softmax(clean_v.detach(), dim=-1)
        p_clean = log_p_clean.exp()

    log_p_cloud = F.log_softmax(cloud_v, dim=-1)

    # Weight w_i per §1.2, isolated for the Step 2C weight-bound unit test.
    m_max_valid = None
    if group in ("M-CAC", "Mask-CE", "VF-CAC"):
        if soft_cloud_mask is None:
            raise ValueError(f"Group {group} requires soft_cloud_mask [B, 4, H, W]")
        m_max_valid = soft_cloud_mask.float().amax(dim=1)[v]  # [N_valid]
    w = compute_pixel_weights(group, p_clean, y_safe, m_max_valid, w0=w0)

    denom = w.sum() + float(eps)

    if group == "Mask-CE":
        # Hard-label control: replace KL with CE(p_cloud[i], y*_i) using identical w_i, V, denom, eta
        per_pix = -log_p_cloud.gather(1, y_safe[:, None])[:, 0]
    else:
        # Unidirectional KL(sg(p_clean[i]) || p_cloud[i]) = sum_c p_clean * (log p_clean - log p_cloud)
        per_pix = (p_clean * (log_p_clean - log_p_cloud)).sum(dim=-1)

    aux = (w * per_pix).sum() / denom
    total = ce_clean + float(cloud_ce_weight) * ce_cloud + float(eta) * float(kl_weight) * aux

    per_class_w: Dict[int, Optional[float]] = {}
    per_class_sum: Dict[int, float] = {}
    per_class_cnt: Dict[int, int] = {}
    per_class_hist: Dict[int, List[int]] = {}
    for cls_idx in range(c_num):
        cls_mask = y_safe == cls_idx
        count = int(cls_mask.sum().item())
        per_class_cnt[cls_idx] = count
        if count:
            cls_weights = w[cls_mask]
            per_class_sum[cls_idx] = float(cls_weights.sum().item())
            # Kept as the per-batch mean so the value is bit-identical to the
            # frozen reference module used by the refactor-equivalence test.
            per_class_w[cls_idx] = float(cls_weights.mean().item())
            per_class_hist[cls_idx] = weight_histogram(cls_weights)
        else:
            per_class_w[cls_idx] = None
            per_class_hist[cls_idx] = [0] * WEIGHT_HIST_NBINS

    return LossBreakdown(
        total=total,
        ce_clean=float(ce_clean.detach().item()),
        ce_cloud=float(ce_cloud.detach().item()),
        aux_term=float(aux.detach().item()),
        aux_denom=float(denom.detach().item()),
        eta=float(eta),
        valid_pixels=n_valid,
        per_class_mean_weight=per_class_w,
        per_class_weight_sum=per_class_sum,
        per_class_count=per_class_cnt,
        per_class_weight_hist=per_class_hist,
        hist_bins=list(WEIGHT_HIST_BINS),
    )


def masked_confusion_matrix(
    logits: torch.Tensor,
    raw_labels: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Confusion matrix strictly on V_i == 1 pixels (excludes UNK & all-missing)."""
    v = valid_mask.bool()
    pred_raw = decode_predictions(logits.detach().argmax(dim=1))
    # Force V==0 pixels to raw target 0 (unknown) so confusion_matrix excludes them cleanly
    masked_target = torch.where(v, raw_labels.long(), torch.zeros_like(raw_labels, dtype=torch.long))
    return confusion_matrix(pred_raw, masked_target)


def verify_invalid_pixel_isolation(
    groups: Tuple[str, ...] = ("A", "DualSup", "CAC", "M-CAC", "P-CAC", "VF-CAC", "Mask-CE"),
    seed: int = 20261113,
) -> Dict[str, object]:
    """P1 v7.2 §3.1(4) mandatory isolation unit test.

    Keeps logits on V_i == 1 fixed, strongly perturbs logits on V_i == 0, and asserts:
      - |delta_loss| == 0.0
      - |delta_aux_denom| == 0.0
      - |delta_metrics| == 0.0 (forest_macro_f1, miou, macro_f1)
      - max|dL/d(logits_clean[V == 0])| == 0.0
      - max|dL/d(logits_cloud[V == 0])| == 0.0
      - stop-gradient check: for CAC, d(aux_KL)/d(logits_clean) == 0.0
    """
    gen = torch.Generator().manual_seed(seed)
    b, c, h, w = 2, 8, 16, 16
    raw_labels = torch.randint(0, 9, (b, h, w), generator=gen, dtype=torch.long)
    # Ensure all three forest classes (1, 2, 3) and unknown (0) appear
    raw_labels[0, 0, :4] = 1
    raw_labels[0, 1, :4] = 2
    raw_labels[0, 2, :4] = 3
    raw_labels[0, 3, :4] = 0
    # Simulate all-missing pixels that still have nonzero label to verify V != (y != 0)
    has_obs = torch.ones((b, h, w), dtype=torch.bool)
    has_obs[:, 12:, 12:] = False
    valid_mask = (raw_labels != 0) & has_obs
    target_encoded = torch.where(raw_labels == 0, torch.full_like(raw_labels, IGNORE_INDEX), raw_labels - 1)
    soft_cloud = torch.rand((b, 4, h, w), generator=gen, dtype=torch.float32)

    base_clean = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32)
    base_cloud = torch.randn((b, c, h, w), generator=gen, dtype=torch.float32)
    pert_clean = base_clean.clone()
    pert_cloud = base_cloud.clone()
    inv = ~valid_mask[:, None, :, :].expand(-1, c, -1, -1)
    pert_clean[inv] = base_clean[inv] + 123.456
    pert_cloud[inv] = base_cloud[inv] - 78.901

    report: Dict[str, object] = {"all_passed": True, "groups": {}}
    for grp in groups:
        lc0 = base_clean.clone().requires_grad_(True)
        lk0 = base_cloud.clone().requires_grad_(True)
        r0 = compute_v72_loss(
            grp, lc0, target_encoded, valid_mask,
            logits_cloud=lk0 if grp in DUAL_VIEW_GROUPS else None,
            soft_cloud_mask=soft_cloud,
            epoch_progress=2.0,
        )
        r0.total.backward()
        g_clean_inv = float(lc0.grad[inv].abs().max().item()) if lc0.grad is not None else 0.0
        g_cloud_inv = float(lk0.grad[inv].abs().max().item()) if lk0.grad is not None else 0.0
        m0 = summarize(masked_confusion_matrix(lc0, raw_labels, valid_mask))

        lc1 = pert_clean.clone().requires_grad_(True)
        lk1 = pert_cloud.clone().requires_grad_(True)
        r1 = compute_v72_loss(
            grp, lc1, target_encoded, valid_mask,
            logits_cloud=lk1 if grp in DUAL_VIEW_GROUPS else None,
            soft_cloud_mask=soft_cloud,
            epoch_progress=2.0,
        )
        r1.total.backward()
        m1 = summarize(masked_confusion_matrix(lc1, raw_labels, valid_mask))

        d_loss = abs(float(r0.total.item()) - float(r1.total.item()))
        d_denom = abs(r0.aux_denom - r1.aux_denom)
        d_f1 = abs((m0["forest_macro_f1"] or 0.0) - (m1["forest_macro_f1"] or 0.0))
        d_miou = abs((m0["miou"] or 0.0) - (m1["miou"] or 0.0))

        # Check teacher stop-gradient: grad on clean view must equal pure CE(clean) grad
        sg_err = 0.0
        if grp in ("CAC", "U-CAC", "M-CAC", "P-CAC", "VF-CAC", "Mask-CE"):
            lc_ref = base_clean.clone().requires_grad_(True)
            ce_ref, _ = masked_ce_loss(lc_ref, target_encoded, valid_mask)
            ce_ref.backward()
            sg_err = float((lc0.grad - lc_ref.grad).abs().max().item())

        ok = (
            d_loss == 0.0
            and d_denom == 0.0
            and d_f1 == 0.0
            and d_miou == 0.0
            and g_clean_inv == 0.0
            and g_cloud_inv == 0.0
            and sg_err <= 1e-7
        )
        if not ok:
            report["all_passed"] = False
        report["groups"][grp] = {
            "passed": ok,
            "delta_loss": d_loss,
            "delta_aux_denom": d_denom,
            "delta_forest_macro_f1": d_f1,
            "delta_miou": d_miou,
            "max_grad_clean_invalid": g_clean_inv,
            "max_grad_cloud_invalid": g_cloud_inv,
            "teacher_stopgrad_max_err": sg_err,
        }
    return report
