"""Step 2C-3: frozen reference network A + image-level gated residual adapters.

The frozen A backbone is a ForestUNet(in_channels=40, num_classes=8,
base_channels=16, use_edge=False).  It is never trained: every parameter keeps
requires_grad=False and `train()` forces the whole backbone into eval() so its
18 BatchNorm2d layers can never touch running_mean / running_var /
num_batches_tracked.

Only two module groups are trainable:
  * ImageCloudGate   -> image-level scalar gate g = sigmoid(logit) in (0, 1)
                        (GroupNorm only, so clean/cloud views cannot pollute
                        BatchNorm statistics).
  * ZeroInitResAdapter residuals, each multiplied by the SAME image-level g,
    attached at one decoder level (`bottleneck`) or at five decoder levels
    (`multiscale`).  `multiscale_plus` uses two stacked zero-init residual
    blocks per level and the wider mid-channel schedule requested for M2_plus.

Mathematical guarantee: with g == 0 (or with the native zero-initialised last
layer of every adapter) every residual term is exactly 0.0, so the forward is
bitwise identical to the frozen A(x).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from forest_unet import ForestUNet


class ImageCloudGate(nn.Module):
    """Image-level clean/cloud discriminator.

    Input  : x [B, 40, 128, 128] (already Z-scored, observation-masked input)
    Output : gate_logit [B, 1, 1, 1], g = sigmoid(gate_logit) in (0, 1).
    Clean images must drive g -> 0 and cloudy images g -> 1.
    """

    def __init__(self, in_channels: int = 40, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
        )
        # Concatenation: x global mean (40) + x global std (40)
        #              + conv global mean (64) + conv global max (64) = 208.
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2 + 128, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"ImageCloudGate expects [B,C,H,W], got {tuple(x.shape)}")
        x_mean = x.mean(dim=(2, 3))
        x_std = x.std(dim=(2, 3), unbiased=False)
        feat = self.conv(x)
        f_mean = feat.mean(dim=(2, 3))
        f_max = feat.amax(dim=(2, 3))
        h = torch.cat([x_mean, x_std, f_mean, f_max], dim=1)
        gate_logit = self.mlp(h)[:, :, None, None]  # [B, 1, 1, 1]
        g = torch.sigmoid(gate_logit)
        return gate_logit, g


class ZeroInitResAdapter(nn.Module):
    """Three-conv residual adapter whose last layer is strictly zero-initialised."""

    def __init__(self, channels: int, mid_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.GroupNorm(min(8, mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, 1, bias=True),
        )
        # Iron rule: the last layer must be exactly zero.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class DoubleZeroInitResAdapter(nn.Module):
    """Two stacked zero-init residual blocks sharing the same image-level gate g.

    Each block's last layer is zero-initialised, so both the initial state and
    any forced g == 0 forward leave the input feature map bitwise unchanged.
    """

    def __init__(self, channels: int, mid_channels: int):
        super().__init__()
        self.block1 = ZeroInitResAdapter(channels, mid_channels)
        self.block2 = ZeroInitResAdapter(channels, mid_channels)

    def forward(self, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        h = h + g * self.block1(h)
        h = h + g * self.block2(h)
        return h


class ZeroInitHeadAdapter(nn.Module):
    """Optional bottleneck-mode logit residual: [B,c,H,W] -> [B,num_classes,H,W].

    Same zero-initialised last layer rule as ZeroInitResAdapter; the final 1x1
    conv is the only channel-changing layer and starts at exactly zero, so the
    forwarded logits are unchanged with g == 0 or at initialisation.
    """

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.GroupNorm(min(8, mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, mid_channels), mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class FrozenAWithGatedAdapter(nn.Module):
    """Frozen A backbone + image-level gate + zero-initialised residual adapters.

    Args:
        a_checkpoint: a v7.2 A checkpoint dict (must carry group == "A"),
            containing "model_config" and "state_dict".
        mode: "bottleneck" (single-scale residual at z, optional head residual),
            "multiscale" (residuals at z / d4 / quarter / half / full), or
            "multiscale_plus" (two wider residual blocks at each of the five
            decoder levels).

    Forward:
        model(x)               -> logits [B, 8, 128, 128]
        model(x, return_gate=True) -> (logits, gate_logit, g)
    """

    def __init__(
        self,
        a_checkpoint: Dict[str, object],
        *,
        mode: str = "multiscale",
        head_residual: Optional[bool] = None,
        gate_hidden: int = 64,
    ):
        super().__init__()
        if mode not in ("bottleneck", "multiscale", "multiscale_plus"):
            raise ValueError(f"Unknown adapter mode: {mode!r}")
        if a_checkpoint.get("group") != "A":
            raise ValueError(f"Expected an A checkpoint, got group={a_checkpoint.get('group')!r}")
        config = dict(a_checkpoint["model_config"])
        if config.get("in_channels") != 40 or config.get("num_classes") != 8:
            raise ValueError(f"Frozen A must be the 40-channel / 8-class trunk, got {config}")
        if config.get("use_edge"):
            raise ValueError("Frozen A must not carry the decoder refinement branch")

        backbone = ForestUNet(**config)
        backbone.load_state_dict(a_checkpoint["state_dict"], strict=True)
        for param in backbone.parameters():
            param.requires_grad_(False)
        backbone.eval()
        self.backbone_a = backbone
        self.a_config = config
        self.mode = mode
        self.head_residual = bool(head_residual) if mode == "bottleneck" else False
        if mode == "bottleneck" and head_residual is None:
            self.head_residual = True

        c = int(config["base_channels"])
        num_classes = int(config["num_classes"])
        self.gate = ImageCloudGate(in_channels=40, hidden=gate_hidden)
        self.adapter_head = (
            ZeroInitHeadAdapter(c, num_classes, c) if self.head_residual else None
        )
        if mode == "multiscale_plus":
            # M2_plus: two stacked residual blocks per level, wider mid channels.
            self.adapter_z = DoubleZeroInitResAdapter(16 * c, 16 * c)
            self.adapter_d4 = DoubleZeroInitResAdapter(8 * c, 8 * c)
            self.adapter_q = DoubleZeroInitResAdapter(4 * c, 8 * c)
            self.adapter_h = DoubleZeroInitResAdapter(2 * c, 4 * c)
            self.adapter_f = DoubleZeroInitResAdapter(c, 4 * c)
        else:
            self.adapter_z = ZeroInitResAdapter(16 * c, 8 * c)
            if mode == "multiscale":
                self.adapter_d4 = ZeroInitResAdapter(8 * c, 4 * c)
                self.adapter_q = ZeroInitResAdapter(4 * c, 2 * c)
                self.adapter_h = ZeroInitResAdapter(2 * c, max(16, c // 2))
                self.adapter_f = ZeroInitResAdapter(c, max(16, c // 2))

        # Inference-time hard threshold: when set > 0 and g < threshold, g is
        # replaced by exactly 0.0. Default 0.0 disables it.
        self.gate_threshold = 0.0

    # ------------------------------------------------------------------ #
    # Frozen-A iron rule: A is ALWAYS in eval() mode, whatever .train() says
    # ------------------------------------------------------------------ #
    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone_a.eval()
        return self

    # ------------------------------------------------------------------ #
    # Trainable parameter bookkeeping
    # ------------------------------------------------------------------ #
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        out = {}
        for name, value in self.state_dict().items():
            if name.startswith("gate.") or name.startswith("adapter_"):
                out[name] = value.detach().cpu().clone()
        return out

    def load_trainables(self, state_dict: Dict[str, torch.Tensor]) -> "FrozenAWithGatedAdapter":
        own = self.trainable_state_dict()
        missing = sorted(set(own) - set(state_dict))
        unexpected = sorted(set(state_dict) - set(own))
        if missing or unexpected:
            raise ValueError(
                f"Trainable state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}"
            )
        full = self.state_dict()
        for name, value in state_dict.items():
            if tuple(full[name].shape) != tuple(value.shape):
                raise ValueError(f"Shape mismatch for {name}: {tuple(value.shape)} vs {tuple(full[name].shape)}")
            full[name] = value
        self.load_state_dict(full, strict=True)
        return self

    def adapter_config(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "head_residual": self.head_residual,
            "gate_hidden": 64,
            "model_config": dict(self.a_config),
        }

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _encode(self, x: torch.Tensor):
        a = self.backbone_a
        e1 = a.enc1(x)
        e2 = a.enc2(a.pool(e1))
        e3 = a.enc3(a.pool(e2))
        e4 = a.enc4(a.pool(e3))
        z = a.bottleneck(a.pool(e4))
        return e1, e2, e3, e4, z

    def _decode(self, z, e1, e2, e3, e4, g):
        a = self.backbone_a
        if self.mode == "bottleneck":
            z_mod = z + g * self.adapter_z(z)
            d4 = a.up4(z_mod, e4)
            quarter = a.up3(d4, e3)
            half = a.up2(quarter, e2)
            full = a.up1(half, e1)
            logits = a.head(full)
            if self.adapter_head is not None:
                logits = logits + g * self.adapter_head(full)
            return logits

        if self.mode == "multiscale_plus":
            z_mod = self.adapter_z(z, g)
            d4 = self.adapter_d4(a.up4(z_mod, e4), g)
            quarter = self.adapter_q(a.up3(d4, e3), g)
            half = self.adapter_h(a.up2(quarter, e2), g)
            full = self.adapter_f(a.up1(half, e1), g)
            return a.head(full)

        z_mod = z + g * self.adapter_z(z)
        d4 = a.up4(z_mod, e4)
        d4 = d4 + g * self.adapter_d4(d4)
        quarter = a.up3(d4, e3)
        quarter = quarter + g * self.adapter_q(quarter)
        half = a.up2(quarter, e2)
        half = half + g * self.adapter_h(half)
        full = a.up1(half, e1)
        full = full + g * self.adapter_f(full)
        return a.head(full)

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        if x.ndim != 4 or x.shape[1] != 40:
            raise ValueError(f"Expected [B,40,H,W] optical input, got {tuple(x.shape)}")
        if min(x.shape[-2:]) < 16 or any(s % 16 for s in x.shape[-2:]):
            raise ValueError("Spatial dimensions must be at least 16 and divisible by 16")
        gate_logit, g = self.gate(x)
        if self.gate_threshold > 0.0:
            g = torch.where(g < self.gate_threshold, torch.zeros_like(g), g)
        e1, e2, e3, e4, z = self._encode(x)
        logits = self._decode(z, e1, e2, e3, e4, g)
        if return_gate:
            return logits, gate_logit, g
        return logits
