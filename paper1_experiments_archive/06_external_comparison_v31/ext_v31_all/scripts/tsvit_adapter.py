#!/usr/bin/env python3
"""TSViT adapter: official DeepSatModels TSViTdense.TSViT architecture, with the ONLY
adaptation being the temporal encoding:
  * official `to_temporal_embedding_input = Linear(366, dim)` (day-of-year one-hot)
    and last-channel date extraction are replaced by a fixed four-season
    `nn.Embedding(4, dim)` indexed by season t=0..3.
  * input is our [B, 4, 10, 128, 128] (no dummy date channel); patch embedding
    consumes all 10 bands identically to official `patch_dim=(num_channels-1)*p^2`
    with original 14-channel PASTIS input where one channel was the date token.
All transformer layers (Temporal class tokens -> Spatial transformer -> pixelwise
patch unpack) and hyper-parameters follow the official implementation verbatim.
Official repo: https://github.com/michaeltrs/DeepSatModels
Pinned commit: 53e655936be088522ec419b3ead38684c20ae1ec (recorded at clone time)
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
PYDEPS = OUT / "pydeps"
OFFICIAL_ROOT = OUT / "third_party" / "DeepSatModels"
for _p in (str(PYDEPS), str(OFFICIAL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch import nn  # noqa: E402
from einops import rearrange, repeat  # noqa: E402
from einops.layers.torch import Rearrange  # noqa: E402

# Load official module.py + TSViTdense.py directly without executing DeepSatModels/models/__init__.py
# (which imports unrelated torchfcn dependency packages), using the official source files verbatim.
import types  # noqa: E402
import numpy as _np  # noqa: E402

_models_pkg = types.ModuleType("models"); _models_pkg.__path__ = [str(OFFICIAL_ROOT / "models")]
_tsvit_pkg = types.ModuleType("models.TSViT"); _tsvit_pkg.__path__ = [str(OFFICIAL_ROOT / "models" / "TSViT")]
sys.modules.setdefault("models", _models_pkg)
sys.modules.setdefault("models.TSViT", _tsvit_pkg)
_spec = importlib.util.spec_from_file_location("models.TSViT.module",
                                               OFFICIAL_ROOT / "models" / "TSViT" / "module.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
sys.modules["models.TSViT.module"] = _mod
_utils_pkg = types.ModuleType("utils"); _utils_pkg.__path__ = [str(OFFICIAL_ROOT / "utils")]
sys.modules.setdefault("utils", _utils_pkg)
_cfg_utils = types.ModuleType("utils.config_files_utils")
def _get_params_values(args, key, default=None):
    return args[key] if (key in args and args[key] is not None) else default
_cfg_utils.get_params_values = _get_params_values
sys.modules["utils.config_files_utils"] = _cfg_utils
_dense_spec = importlib.util.spec_from_file_location("deepsatmodels_tsvitdense",
                                                     OFFICIAL_ROOT / "models" / "TSViT" / "TSViTdense.py")
_dense = importlib.util.module_from_spec(_dense_spec)
_dense_spec.loader.exec_module(_dense)
Transformer = _dense.Transformer

OFFICIAL_COMMIT = "53e655936be088522ec419b3ead38684c20ae1ec"


def official_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(OFFICIAL_ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return OFFICIAL_COMMIT


class TSViTSeasonDense(nn.Module):
    """Official TSViT dense segmentation model with fixed four-season embedding."""

    def __init__(self, patch_size=4, img_res=128, num_classes=8, num_frames=4,
                 num_channels=10, dim=128, temporal_depth=4, spatial_depth=4,
                 heads=4, dim_head=32, mlp_dim=256, dropout=0.1, emb_dropout=0.1,
                 pool="cls"):
        super().__init__()
        assert pool in {"cls", "mean"}
        assert img_res % patch_size == 0
        self.image_size = int(img_res)
        self.patch_size = int(patch_size)
        self.num_patches_1d = self.image_size // self.patch_size
        self.num_classes = int(num_classes)
        self.num_frames = int(num_frames)
        self.num_channels = int(num_channels)
        self.dim = int(dim)
        self.temporal_depth = int(temporal_depth)
        self.spatial_depth = int(spatial_depth)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.mlp_dim = int(mlp_dim)
        self.dropout_p = float(dropout)
        self.emb_dropout = float(emb_dropout)
        self.pool = pool

        num_patches = self.num_patches_1d ** 2
        patch_dim = self.num_channels * self.patch_size ** 2
        # identical to official Rearrange + Linear, without date channel
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> (b h w) t (p1 p2 c)',
                      p1=self.patch_size, p2=self.patch_size),
            nn.Linear(patch_dim, self.dim),
        )
        # ADAPTATION: fixed four-season embedding (official: Linear(366, dim) on date one-hot)
        self.season_embedding = nn.Embedding(self.num_frames, self.dim)
        self.temporal_token = nn.Parameter(torch.randn(1, self.num_classes, self.dim))
        self.temporal_transformer = Transformer(
            self.dim, self.temporal_depth, self.heads, self.dim_head, self.mlp_dim, self.dropout_p)
        self.space_pos_embedding = nn.Parameter(torch.randn(1, num_patches, self.dim))
        self.space_transformer = Transformer(
            self.dim, self.spatial_depth, self.heads, self.dim_head, self.mlp_dim, self.dropout_p)
        self.dropout = nn.Dropout(self.emb_dropout)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.patch_size ** 2),
        )

    def forward(self, x):
        """x [B,4,10,H,W] standardized reflectance -> logits [B,8,H,W]."""
        if x.ndim != 5 or tuple(x.shape[1:3]) != (self.num_frames, self.num_channels):
            raise ValueError(f"Expected [B,{self.num_frames},{self.num_channels},H,W], got {tuple(x.shape)}")
        B, T, C, H, W = x.shape
        if H != self.image_size or W != self.image_size:
            raise ValueError(f"Expected {self.image_size}x{self.image_size}, got {H}x{W}")
        seasons = torch.arange(T, device=x.device)
        temporal_pos_embedding = self.season_embedding(seasons).unsqueeze(0).expand(B, T, self.dim)
        x = self.to_patch_embedding(x)                 # [B*Np, T, dim]
        x = x.reshape(B, -1, T, self.dim)              # [B, Np, T, dim]
        x = x + temporal_pos_embedding.unsqueeze(1)
        x = x.reshape(-1, T, self.dim)                 # [B*Np, T, dim]
        cls_temporal_tokens = repeat(self.temporal_token, '() N d -> b N d',
                                     b=B * self.num_patches_1d ** 2)
        x = torch.cat((cls_temporal_tokens, x), dim=1)
        x = self.temporal_transformer(x)
        x = x[:, :self.num_classes]
        x = x.reshape(B, self.num_patches_1d ** 2, self.num_classes, self.dim)
        x = x.permute(0, 2, 1, 3).reshape(B * self.num_classes, self.num_patches_1d ** 2, self.dim)
        x = x + self.space_pos_embedding
        x = self.dropout(x)
        x = self.space_transformer(x)
        x = self.mlp_head(x.reshape(-1, self.dim))
        x = x.reshape(B, self.num_classes, self.num_patches_1d ** 2, self.patch_size ** 2)
        x = rearrange(x, 'b c (h1 w1) (p1 p2) -> b c (h1 p1) (w1 p2)',
                      h1=self.num_patches_1d, w1=self.num_patches_1d,
                      p1=self.patch_size, p2=self.patch_size)
        return x

    def config(self):
        return {
            "model": "TSViTSeasonDense",
            "official_repo": "michaeltrs/DeepSatModels",
            "official_commit": official_commit(),
            "adaptation": "official TSViTdense.TSViT architecture; only date encoding replaced by "
                          "fixed four-season nn.Embedding(4,dim) (no day-of-year features, no dummy date channel)",
            "img_res": self.image_size, "patch_size": self.patch_size,
            "num_classes": self.num_classes, "max_seq_len": self.num_frames,
            "num_channels": self.num_channels, "dim": self.dim,
            "temporal_depth": self.temporal_depth, "spatial_depth": self.spatial_depth,
            "heads": self.heads, "dim_head": self.dim_head, "mlp_dim": self.mlp_dim,
            "dropout": self.dropout_p, "emb_dropout": self.emb_dropout, "pool": self.pool,
        }

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total": int(total), "total_m": float(total / 1e6)}
