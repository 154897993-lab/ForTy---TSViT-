#!/usr/bin/env python3
"""Frozen losses for E03 (Cloud-JSD) and E04 (MT-sup), restricted to V==1 pixels."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def jsd_symmetric_loss(logits_clean: torch.Tensor, logits_cloud: torch.Tensor,
                       valid_mask: torch.Tensor) -> torch.Tensor:
    """Standard symmetric Jensen-Shannon divergence over V==1 pixels, both branches keep gradients.

    User-confirmed formula (AugMix official convention, bounded in [0, ln 2]):
      log_p_c = log_softmax(z_c), log_p_h = log_softmax(z_h)
      p_c, p_h = exp(log_p_c), exp(log_p_h)
      log_p_mix = log(clamp(0.5*(p_c+p_h), min=1e-7))
      JSD = 0.5*((p_c*(log_p_c - log_p_mix)).sum(-1) + (p_h*(log_p_h - log_p_mix)).sum(-1)), mean over V==1.
    """
    v = valid_mask.bool()
    count = int(v.sum().item())
    if count == 0:
        return logits_clean.new_zeros((), dtype=torch.float32)
    lc = logits_clean.float().movedim(1, -1)[v]
    lh = logits_cloud.float().movedim(1, -1)[v]
    log_p_c = F.log_softmax(lc, dim=-1)
    log_p_h = F.log_softmax(lh, dim=-1)
    p_c, p_h = log_p_c.exp(), log_p_h.exp()
    log_p_mix = torch.clamp(0.5 * (p_c + p_h), min=1e-7).log()
    jsd = 0.5 * ((p_c * (log_p_c - log_p_mix)).sum(dim=-1)
                 + (p_h * (log_p_h - log_p_mix)).sum(dim=-1))
    return jsd.mean()


def masked_complementary_l2(p1: torch.Tensor, p2: torch.Tensor,
                            valid_mask: torch.Tensor) -> torch.Tensor:
    """L_cm = mean over V==1 pixels of sum over 8 classes of (p1 - p2)^2.

    p1, p2: [B, C, H, W] probabilities (already softmax); class-dim sum, valid-pixel mean.
    """
    v = valid_mask.bool()
    count = int(v.sum().item())
    if count == 0:
        return p1.new_zeros((), dtype=torch.float32)
    a = p1.float().movedim(1, -1)[v]
    b = p2.float().movedim(1, -1)[v]
    return ((a - b) ** 2).sum(dim=-1).mean()


def mt_sup_lcm_from_logits(logits1: torch.Tensor, logits2: torch.Tensor,
                           valid_mask: torch.Tensor) -> torch.Tensor:
    p1 = torch.softmax(logits1.float(), dim=1)
    p2 = torch.softmax(logits2.float(), dim=1)
    return masked_complementary_l2(p1, p2, valid_mask)
