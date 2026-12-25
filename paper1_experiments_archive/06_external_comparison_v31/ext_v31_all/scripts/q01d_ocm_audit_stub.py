#!/usr/bin/env python3
"""Minimal import-time shim used on the two freshly added A10G servers.

The frozen v7.2 helper ocm_v31_common.py imports q01d_ocm_audit at import time,
solely for its import-time strict-fp32 side effects (TF32 disabled).  The
original audit module also imports omnicloudmask, which is not installed in the
historical .venv-exact used on those servers.  E05 standard evaluation never
calls any OCM function; this shim reproduces only the strict-fp32 side effects.
"""
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
