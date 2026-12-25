"""Patch step2c_v73_2c1/repo/{v72_losses.py, train_v72.py} for Step 2C-1:
  - clean_bn_cloud_forward(net): momentum=0.0 during x_cloud forward while
    strictly keeping BatchNorm2d.training=True (never bn.eval()).
  - --clean-bn, --cloud-ce-weight (alpha), --kl-weight (lambda) CLI flags and
    provenance recording.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path("/home/ubuntu/paper1-v72/step2c_v73_2c1/repo")


def patch_losses() -> None:
    path = REPO / "v72_losses.py"
    text = path.read_text(encoding="utf-8")
    if "cloud_ce_weight: float = 1.0" in text:
        print("[patch] v72_losses.py already patched")
        return

    old_sig = """    w0: float = KL_WEIGHT_BASE_W0,
    eps: float = DEFAULT_EPS,
) -> LossBreakdown:"""
    new_sig = """    w0: float = KL_WEIGHT_BASE_W0,
    eps: float = DEFAULT_EPS,
    cloud_ce_weight: float = 1.0,
    kl_weight: float = 1.0,
) -> LossBreakdown:"""
    assert old_sig in text, "compute_v72_loss signature not found"
    text = text.replace(old_sig, new_sig, 1)

    old_dual = """    if group == "DualSup" or n_valid == 0:
        total = ce_clean + ce_cloud"""
    new_dual = """    if group == "DualSup" or n_valid == 0:
        total = ce_clean + float(cloud_ce_weight) * ce_cloud"""
    assert old_dual in text, "DualSup loss line not found"
    text = text.replace(old_dual, new_dual, 1)

    old_total = """    aux = (w * per_pix).sum() / denom
    total = ce_clean + ce_cloud + float(eta) * aux"""
    new_total = """    aux = (w * per_pix).sum() / denom
    total = ce_clean + float(cloud_ce_weight) * ce_cloud + float(eta) * float(kl_weight) * aux"""
    assert old_total in text, "CAC total loss line not found"
    text = text.replace(old_total, new_total, 1)

    path.write_text(text, encoding="utf-8")
    print("[patch] v72_losses.py patched successfully")


def patch_train() -> None:
    path = REPO / "train_v72.py"
    text = path.read_text(encoding="utf-8")
    if "def clean_bn_cloud_forward(" in text:
        print("[patch] train_v72.py already patched")
        return

    old_import = "import argparse\n"
    new_import = "import argparse\nfrom contextlib import contextmanager\n"
    assert old_import in text
    text = text.replace(old_import, new_import, 1)

    ctx_code = '''
@contextmanager
def clean_bn_cloud_forward(net: torch.nn.Module):
    """Freeze BN running stats during x_cloud forward via momentum=0.0.

    Strictly keeps every BatchNorm2d in train() mode (using current-batch stats
    to normalize x_cloud) and NEVER calls bn.eval(). Restores original momentum
    and num_batches_tracked on exit so running_mean/var/count are strictly
    unaffected by x_cloud.
    """
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    saved = []
    for m in bns:
        if not m.training:
            raise RuntimeError("clean_bn_cloud_forward requires BatchNorm2d in train() mode, never eval()")
        saved.append((m, m.momentum, m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None))
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, mom, nbt in saved:
            m.momentum = mom
            if nbt is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(nbt)


def git_head_commit'''
    assert "def git_head_commit" in text
    text = text.replace("def git_head_commit", ctx_code, 1)

    old_prov = '''        "kl_warmup_mode": args.kl_warmup_mode, "precision": args.precision, **initial,'''
    new_prov = '''        "kl_warmup_mode": args.kl_warmup_mode, "precision": args.precision,
        "clean_bn": bool(args.clean_bn), "cloud_ce_weight": float(args.cloud_ce_weight),
        "kl_weight": float(args.kl_weight), **initial,'''
    assert old_prov in text, "provenance block not found"
    text = text.replace(old_prov, new_prov, 1)

    old_cfg = '''            "kl_warmup_epochs": args.kl_warmup_epochs, "kl_warmup_mode": args.kl_warmup_mode,'''
    new_cfg = '''            "kl_warmup_epochs": args.kl_warmup_epochs, "kl_warmup_mode": args.kl_warmup_mode,
            "clean_bn": bool(args.clean_bn), "cloud_ce_weight": float(args.cloud_ce_weight),
            "kl_weight": float(args.kl_weight),'''
    assert old_cfg in text, "training_config block not found"
    text = text.replace(old_cfg, new_cfg, 1)

    old_fwd = '''                if is_dual:
                    x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=True))
                    logits_cloud = net(x_cloud).float()
                    soft_mask = batch["soft_mask"].to(device, non_blocking=True)'''
    new_fwd = '''                if is_dual:
                    x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=True))
                    if args.clean_bn:
                        with clean_bn_cloud_forward(net):
                            logits_cloud = net(x_cloud).float()
                    else:
                        logits_cloud = net(x_cloud).float()
                    soft_mask = batch["soft_mask"].to(device, non_blocking=True)'''
    assert old_fwd in text, "dual forward block not found"
    text = text.replace(old_fwd, new_fwd, 1)

    old_loss = '''                bd = compute_v72_loss(
                    args.group,
                    logits_clean,
                    target,
                    valid_mask,
                    logits_cloud=logits_cloud,
                    soft_cloud_mask=soft_mask,
                    epoch_progress=e_prog,
                    warmup_epochs=args.kl_warmup_epochs,
                )'''
    new_loss = '''                bd = compute_v72_loss(
                    args.group,
                    logits_clean,
                    target,
                    valid_mask,
                    logits_cloud=logits_cloud,
                    soft_cloud_mask=soft_mask,
                    epoch_progress=e_prog,
                    warmup_epochs=args.kl_warmup_epochs,
                    cloud_ce_weight=args.cloud_ce_weight,
                    kl_weight=args.kl_weight,
                )'''
    assert old_loss in text, "compute_v72_loss call not found"
    text = text.replace(old_loss, new_loss, 1)

    old_args = '''    p.add_argument("--kl-warmup-mode", choices=("epoch", "step"), default="epoch")'''
    new_args = '''    p.add_argument("--kl-warmup-mode", choices=("epoch", "step"), default="epoch")
    p.add_argument("--clean-bn", action="store_true",
                   help="Step 2C-1 Clean-BN: set BN momentum=0.0 during x_cloud forward while keeping bn.train()")
    p.add_argument("--cloud-ce-weight", type=float, default=1.0,
                   help="Step 2C-1 cloud-view CE weight alpha (default 1.0)")
    p.add_argument("--kl-weight", type=float, default=1.0,
                   help="Step 2C-1 KL consistency weight lambda (default 1.0)")'''
    assert old_args in text, "kl-warmup-mode arg not found"
    text = text.replace(old_args, new_args, 1)

    path.write_text(text, encoding="utf-8")
    print("[patch] train_v72.py patched successfully")


if __name__ == "__main__":
    patch_losses()
    patch_train()
