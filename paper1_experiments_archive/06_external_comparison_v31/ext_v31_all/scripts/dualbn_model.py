#!/usr/bin/env python3
"""ForestUNetDualBN (E01/E02, Q01a smoke): all conv/encoder/decoder/head shared;
every nn.BatchNorm2d replaced by two completely independent clean_bn / cloud_bn
modules (separate running stats + affine gamma/beta)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DualBatchNorm2d(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.clean_bn = nn.BatchNorm2d(num_features)
        self.cloud_bn = nn.BatchNorm2d(num_features)

    def forward(self, x, branch: str):
        if branch == "clean":
            return self.clean_bn(x)
        if branch == "cloud":
            return self.cloud_bn(x)
        raise ValueError(f"unknown branch {branch!r}")


class DualDoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = DualBatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = DualBatchNorm2d(out_channels)

    def forward(self, x, branch):
        x = F.relu(self.bn1(self.conv1(x), branch), inplace=True)
        x = F.relu(self.bn2(self.conv2(x), branch), inplace=True)
        return x


class DualUp(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = DualDoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x, skip, branch):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1), branch)


class ForestUNetDualBN(nn.Module):
    def __init__(self, in_channels=40, num_classes=8, base_channels=16):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        c = base_channels
        self.enc1 = DualDoubleConv(in_channels, c)
        self.enc2 = DualDoubleConv(c, 2 * c)
        self.enc3 = DualDoubleConv(2 * c, 4 * c)
        self.enc4 = DualDoubleConv(4 * c, 8 * c)
        self.bottleneck = DualDoubleConv(8 * c, 16 * c)
        self.pool = nn.MaxPool2d(2)
        self.up4 = DualUp(16 * c, 8 * c, 8 * c)
        self.up3 = DualUp(8 * c, 4 * c, 4 * c)
        self.up2 = DualUp(4 * c, 2 * c, 2 * c)
        self.up1 = DualUp(2 * c, c, c)
        self.head = nn.Conv2d(c, num_classes, 1)

    def forward(self, x, branch="clean"):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected [B,{self.in_channels},H,W], got {tuple(x.shape)}")
        e1 = self.enc1(x, branch)
        e2 = self.enc2(self.pool(e1), branch)
        e3 = self.enc3(self.pool(e2), branch)
        e4 = self.enc4(self.pool(e3), branch)
        z = self.bottleneck(self.pool(e4), branch)
        d4 = self.up4(z, e4, branch)
        d3 = self.up3(d4, e3, branch)
        d2 = self.up2(d3, e2, branch)
        full = self.up1(d2, e1, branch)
        return self.head(full)

    def config(self):
        return {"model": "ForestUNetDualBN", "in_channels": self.in_channels,
                "num_classes": self.num_classes, "base_channels": self.base_channels}

    def parameter_counts(self):
        total = int(sum(p.numel() for p in self.parameters()))
        bn = int(sum(p.numel() for m in self.modules() if isinstance(m, DualBatchNorm2d)
                     for p in m.parameters()))
        return {"total": total, "bn_affine_total": bn, "shared_non_bn": total - bn}
