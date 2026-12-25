"""P1 v7.2 training, Step 1 CPU batch verification & 200-step GPU benchmark entry.

Strictly implements P1 v7.2 §1.2, §2.1, §3.1, §4.3:
  - Sequential clean -> cloud dual forward pass (shared weights & BN stats;
    concatenating 2B in a single forward pass is strictly forbidden).
  - Groups: A, G, DualSup, CAC (U-CAC), M-CAC, P-CAC, VF-CAC, Mask-CE.
  - Adam + linear warmup + cosine LR (1e-3 -> 1e-5), KL ramp-up eta(e) = min(1, e/2).
  - Step 1 modes:
      --cpu-verify-batch : CPU joint check with Ruan (normalization, O/V masks,
                           B8>B4 forest physics check, V==0 loss/grad isolation,
                           DualSup/CAC cloud-instance parity).
      --max-steps 200    : 200-step GPU/CPU timing & peak-VRAM benchmark with
                           separate data/train/val/save wall-clock breakdown.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import DataLoader

import cloud_haze_v2 as v2
from forest_unet import ForestUNet, MODEL_VERSION
from forty_adapter import flatten_s2
from metrics_reference import summarize
from v72_data import (
    ForTyV72Dataset,
    NormStats,
    SyntheticForTyV72Dataset,
    file_sha256,
)
from v72_eval_common import (
    VAL_FULL_COUNT,
    build_forest_unet,
    initialization_hashes,
    load_checkpoint,
    require_frozen_cloud,
    strict_rows,
    write_json,
)
from v72_losses import (
    DUAL_VIEW_GROUPS,
    V72_GROUPS,
    WEIGHT_HIST_BINS,
    compute_v72_loss,
    masked_confusion_matrix,
    merge_per_class_weight_stats,
    summarize_per_class_weight_hist,
    summarize_per_class_weight_stats,
    verify_invalid_pixel_isolation,
)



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


def git_head_commit(*, full=False) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", *(["--short"] if not full else []), "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.benchmark = False


def dataset_mode_for_group(group: str) -> str:
    if group == "A":
        return "clean"
    if group == "G":
        return "g"
    return "dual"


def training_loader(dataset, epoch, seed, batch_size, workers, *, pin_memory=False):
    dataset.set_epoch(epoch)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed + epoch),
        num_workers=workers, pin_memory=pin_memory, drop_last=False,
    )


def selection_dataset(args, norm):
    if not args.select_val_manifest:
        raise ValueError("--select-val-manifest is required for last-three selection")
    rows = strict_rows(args.select_val_manifest, "validation")
    if args.selection_smoke and torch.device(args.device).type != "cpu":
        raise ValueError("--selection-smoke is restricted to CPU")
    if not args.selection_smoke and len(rows) != VAL_FULL_COUNT:
        raise ValueError(f"Selection requires all {VAL_FULL_COUNT} validation samples")
    return ForTyV72Dataset(
        args.select_val_manifest, "validation", norm, mode="clean", augment_geom=False,
        data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
        storage=args.storage, scale_mode=args.scale_mode, allow_test=False,
        verify_sha256=not args.skip_sha256_check,
    )


def score_selection(net, loader, device):
    result = evaluate_clean(net, loader, device)
    if result["samples"] != len(loader.dataset):
        raise ValueError("A selection evaluation must consume the entire manifest")
    if result["metrics"]["forest_macro_f1"] is None:
        raise ValueError("Selection requires support for all three forest classes")
    return result


def validation_loader(dataset, args, device):
    return DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=device.type == "cuda")


def atomic_torch_save(payload, path):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_epoch_boundary(out_dir, provenance, steps_per_epoch):
    path = out_dir / "last.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("epoch_boundary_version") != 1:
        raise ValueError("last.pt is not a resumable epoch-boundary checkpoint")
    previous = state["provenance"]
    differences = sorted(key for key in previous.keys() | provenance.keys()
                         if key not in previous or key not in provenance or previous[key] != provenance[key])
    if differences:
        raise ValueError(f"Resume provenance mismatch: {', '.join(differences)}")
    if any(state[key] != provenance[key] for key in ("group", "seed")):
        raise ValueError("Resume checkpoint group or seed conflicts with its provenance")
    epoch = state["epoch"]
    if epoch == provenance["epochs"]:
        raise ValueError("No remaining epochs: last.pt is already complete")
    if not 1 <= epoch < provenance["epochs"]:
        raise ValueError("Invalid last.pt epoch")

    history = state["history"]
    step = 0
    for i, row in enumerate(history, 1):
        step += row["steps_in_epoch"]
        if row["epoch"] != i or not 0 <= row["steps_in_epoch"] <= steps_per_epoch or row["global_step"] != step:
            raise ValueError("Resume history does not match its epoch boundaries")
    if (len(history) != epoch or step != state["global_step"]
        or state["scheduler"]["last_epoch"] != step
        or state["scheduler"]["_last_lr"] != [pg["lr"] for pg in state["optimizer"]["param_groups"]]):
        raise ValueError("Resume step, optimizer, scheduler or history state is inconsistent")
    timing_fields = ("data_load_s", "forward_backward_s", "monitor_validation_s",
                     "selection_validation_s", "checkpoint_save_s", "total_wall_s")
    if any(not math.isfinite(state["timing_seconds"].get(key, float("nan"))) or state["timing_seconds"][key] < 0
           for key in timing_fields):
        raise ValueError("Resume timing state is incomplete or invalid")
    candidates = state["selection_candidates"]
    expected = (list(range(max(1, provenance["epochs"] - 2), epoch + 1))
                if provenance["selection_scope"] == "S0_last_three" else [])
    if [row["epoch"] for row in candidates] != expected:
        raise ValueError("Resume candidate history does not match the completed epochs")
    for row in candidates:
        name = f"epoch_{row['epoch']}.pt"
        if row["path"] != name or not (out_dir / name).is_file():
            raise ValueError(f"Resume requires candidate {name}")
        if file_sha256(out_dir / name) != row["candidate_sha256"]:
            raise ValueError(f"Resume candidate digest mismatch: {name}")
    return state


def sign_selection(out_dir, candidates, epochs):
    candidates = sorted(candidates, key=lambda item: item["epoch"])
    if [item["epoch"] for item in candidates] != list(range(max(1, epochs - 2), epochs + 1)):
        raise ValueError("Expected exactly the three final training epochs")
    scores = [{key: item[key] for key in ("epoch", "s0_forest_macro_f1", "candidate_sha256")}
              for item in candidates]
    scored = [item for item in candidates if item["s0_forest_macro_f1"] is not None]
    if not scored:
        return {"last3_select_s0_scores": scores, "selected_last3_epoch": None, "best_pt_sha256": None}
    best = max(scored, key=lambda item: (item["s0_forest_macro_f1"], -item["epoch"]))
    chosen = torch.load(out_dir / best["path"], map_location="cpu", weights_only=True)
    selection = {"scene": "S0", "metric": "forest_macro_f1", "tie_break": "earlier_epoch",
                 "last3_select_s0_scores": scores, "selected_last3_epoch": best["epoch"]}
    chosen["val_select_clean"] = best["result"]
    chosen["provenance"] = {**chosen["provenance"], **selection}
    best_path = out_dir / "best.pt"
    atomic_torch_save(chosen, best_path)
    selection["best_pt_sha256"] = file_sha256(best_path)
    return selection


def selection_row(path, epoch, result):
    return {"path": str(path.resolve()), "epoch": epoch, "result": result,
            "s0_forest_macro_f1": result["metrics"]["forest_macro_f1"],
            "candidate_sha256": file_sha256(path)}


def offline_select(args):
    if args.epochs < 3 or not args.norm_stats:
        raise ValueError("Offline selection requires at least 3 epochs and --norm-stats")
    if args.val_limit is not None or args.val_max_batches is not None:
        raise ValueError("Offline selection cannot be capped")
    device = torch.device(args.device)
    norm = NormStats.from_json(args.norm_stats)
    loader = validation_loader(selection_dataset(args, norm), args, device)
    select_sha = file_sha256(args.select_val_manifest)
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").exists():
        raise ValueError(f"Offline best.pt already exists: {out_dir}")
    rows = []
    contract = None
    timing_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for path in args.select_checkpoints:
        model, checkpoint = load_checkpoint(path, norm.sha256)
        p = checkpoint["provenance"]
        if p.get("select_val_manifest_sha256") != select_sha or p.get("planned_epochs") != args.epochs:
            raise ValueError(f"Selection manifest or schedule differs from checkpoint {path}")
        expected = "interface_smoke" if args.selection_smoke else "research"
        if p.get("purpose") != expected:
            raise ValueError(f"Checkpoint purpose must be {expected}: {path}")
        this_contract = (checkpoint["group"], checkpoint["seed"], checkpoint["model_config"], p)
        if contract is not None and this_contract != contract:
            raise ValueError("The three candidates must come from the same run contract")
        contract = this_contract
        rows.append(selection_row(path, checkpoint["epoch"], score_selection(model.to(device), loader, device)))
    evaluation_s = time.perf_counter() - timing_start
    sign_start = time.perf_counter()
    selection = sign_selection(out_dir, rows, args.epochs)
    summary = {**contract[3], "group": contract[0], "seed": contract[1], "mode": "offline_selection",
               **selection, "selection_samples": len(loader.dataset),
               "timing_seconds": {"selection_validation_s": evaluation_s,
                                  "checkpoint_save_s": time.perf_counter() - sign_start},
               "peak_vram_allocated_mb": (torch.cuda.max_memory_allocated(device) / 2**20
                                          if device.type == "cuda" else 0.0)}
    write_json(out_dir / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def make_lr_lambda(total_steps: int, warmup_steps: int, lr_max: float, lr_min: float):
    ratio_min = float(lr_min) / max(float(lr_max), 1e-12)

    def _lr_scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return ratio_min + (1.0 - ratio_min) * cosine

    return _lr_scale


def evaluate_clean(
    net: ForestUNet,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate strictly on clean S0 inputs and V_i == 1 pixels."""
    net.eval()
    total_cm = torch.zeros(9, 9, dtype=torch.int64)
    n_batches = 0
    n_samples = 0
    with torch.no_grad():
        for batch in loader:
            x = flatten_s2(batch["s2_clean"].to(device, non_blocking=True))
            logits = net(x)
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Non-finite logits during validation")
            total_cm += masked_confusion_matrix(
                logits.cpu(), batch["label_raw"], batch["valid_mask"]
            )
            n_batches += 1
            n_samples += len(batch["id"])
            if max_batches is not None and n_batches >= max_batches:
                break
    return {
        "batches": n_batches,
        "samples": n_samples,
        "valid_pixels": int(total_cm.sum().item()),
        "metrics": summarize(total_cm),
    }


def _check_batch_health(batch: Dict[str, torch.Tensor], name: str) -> Dict[str, object]:
    """Verify O/V masks, post-Z-score O==0 zeroing, [0,1] reflectance, and B8 > B4."""
    ref = batch["s2_clean_ref"]   # [B, 4, 128, 128, 10]
    clean_z = batch["s2_clean"]
    cloud_z = batch["s2_cloud"]
    obs = batch["obs_mask"].bool()
    valid_v = batch["valid_mask"].bool()
    raw_lbl = batch["label_raw"]

    obs_true_ref = ref[obs]
    ref_in_01 = bool(
        obs_true_ref.numel() > 0
        and torch.isfinite(obs_true_ref).all()
        and float(obs_true_ref.min().item()) >= 0.0
        and float(obs_true_ref.max().item()) <= 1.0
    )
    z_finite = bool(torch.isfinite(clean_z).all() and torch.isfinite(cloud_z).all())

    inv_obs = ~obs
    clean_o0_max = float(clean_z[inv_obs].abs().max().item()) if bool(inv_obs.any()) else 0.0
    cloud_o0_max = float(cloud_z[inv_obs].abs().max().item()) if bool(inv_obs.any()) else 0.0

    # Forest pixels (classes 1, 2, 3) physical check: B8 (idx 6) > B4 (idx 2)
    forest_pix = ((raw_lbl >= 1) & (raw_lbl <= 3))[:, None, :, :] & obs[..., 6] & obs[..., 2]
    if bool(forest_pix.any()):
        b8_gt_b4_ratio = float((ref[..., 6][forest_pix] > ref[..., 2][forest_pix]).float().mean().item())
    else:
        b8_gt_b4_ratio = None

    # Confirm V excludes UNK_ID==0 and all-missing pixels
    has_any_obs = obs.any(dim=(1, 4))  # [B, 128, 128]
    v_exact = bool(torch.equal(valid_v, (raw_lbl != 0) & has_any_obs))

    passed = (
        ref_in_01
        and z_finite
        and clean_o0_max == 0.0
        and cloud_o0_max == 0.0
        and v_exact
        and (b8_gt_b4_ratio is None or b8_gt_b4_ratio > 0.90)
    )
    return {
        "split": name,
        "batch_size": int(ref.shape[0]),
        "passed": passed,
        "reflectance_O1_in_01": ref_in_01,
        "zscore_all_finite": z_finite,
        "clean_z_at_O0_max_abs": clean_o0_max,
        "cloud_z_at_O0_max_abs": cloud_o0_max,
        "valid_mask_V_exact": v_exact,
        "forest_B8_gt_B4_ratio": b8_gt_b4_ratio,
        "valid_pixel_fraction": float(valid_v.float().mean().item()),
    }


def run_cpu_verify_batch(args: argparse.Namespace) -> None:
    """Step 1 joint CPU batch verification for Gao Hui & Ruan Yecheng."""
    seed_everything(args.seed, deterministic=True)
    norm_stats = (
        NormStats.from_json(args.norm_stats) if args.norm_stats else NormStats.default_smoke()
    )

    if args.synthetic_smoke:
        train_ds_dual = SyntheticForTyV72Dataset(
            max(args.batch_size, 8), norm_stats, mode="dual", train_seed=args.seed, epoch=1, augment_geom=True
        )
        train_ds_cac = SyntheticForTyV72Dataset(
            max(args.batch_size, 8), norm_stats, mode="dual", train_seed=args.seed, epoch=1, augment_geom=True
        )
        val_ds = SyntheticForTyV72Dataset(
            max(args.batch_size, 8), norm_stats, mode="eval", eval_scene="S0", augment_geom=False, id_offset=950000
        )
    else:
        if not args.train_manifest or not args.val_manifest:
            raise ValueError("Real mode requires --train-manifest and --val-manifest (or pass --synthetic-smoke)")
        train_ds_dual = ForTyV72Dataset(
            args.train_manifest, "train", norm_stats,
            data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
            storage=args.storage, scale_mode=args.scale_mode, mode="dual",
            train_seed=args.seed, epoch=1, augment_geom=True,
            verify_sha256=not args.skip_sha256_check, limit=args.batch_size,
        )
        train_ds_cac = ForTyV72Dataset(
            args.train_manifest, "train", norm_stats,
            data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
            storage=args.storage, scale_mode=args.scale_mode, mode="dual",
            train_seed=args.seed, epoch=1, augment_geom=True,
            verify_sha256=not args.skip_sha256_check, limit=args.batch_size,
        )
        val_ds = ForTyV72Dataset(
            args.val_manifest, "validation", norm_stats,
            data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
            storage=args.storage, scale_mode=args.scale_mode, mode="eval",
            eval_scene="S0", augment_geom=False,
            verify_sha256=not args.skip_sha256_check, limit=args.batch_size,
        )

    tb_dual = next(iter(DataLoader(train_ds_dual, batch_size=min(args.batch_size, len(train_ds_dual)), shuffle=False)))
    tb_cac = next(iter(DataLoader(train_ds_cac, batch_size=min(args.batch_size, len(train_ds_cac)), shuffle=False)))
    vb = next(iter(DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)), shuffle=False)))

    # Step-level cloud instance parity between DualSup and CAC
    cloud_parity_err = float((tb_dual["s2_cloud"] - tb_cac["s2_cloud"]).abs().max().item())
    mask_parity_err = float((tb_dual["soft_mask"] - tb_cac["soft_mask"]).abs().max().item())

    # Sequential clean -> cloud forward check + backward pass on real/smoke batch
    net = ForestUNet(in_channels=40, num_classes=8, base_channels=args.base_channels, use_edge=False)
    net.train()
    logits_clean = net(flatten_s2(tb_cac["s2_clean"]))
    logits_cloud = net(flatten_s2(tb_cac["s2_cloud"]))
    loss_cac = compute_v72_loss(
        "CAC", logits_clean, tb_cac["target"], tb_cac["valid_mask"],
        logits_cloud=logits_cloud, soft_cloud_mask=tb_cac["soft_mask"], epoch_progress=1.0,
    )
    loss_cac.total.backward()
    grads_finite = all(
        (p.grad is None or bool(torch.isfinite(p.grad).all())) for p in net.parameters()
    )

    iso_report = verify_invalid_pixel_isolation()
    train_health = _check_batch_health(tb_cac, "train")
    val_health = _check_batch_health(vb, "validation")

    all_passed = (
        train_health["passed"]
        and val_health["passed"]
        and iso_report["all_passed"]
        and cloud_parity_err == 0.0
        and mask_parity_err == 0.0
        and grads_finite
    )
    train_manifest_sha256 = (
        file_sha256(Path(args.train_manifest))
        if args.train_manifest and Path(args.train_manifest).is_file()
        else None
    )
    val_manifest_sha256 = (
        file_sha256(Path(args.val_manifest))
        if args.val_manifest and Path(args.val_manifest).is_file()
        else None
    )
    summary = {
        "mode": "cpu_verify_batch",
        "purpose": "synthetic" if args.synthetic_smoke else "research",
        "git_commit": git_head_commit(),
        "cloud_haze_v2_sha256": v2.source_sha256(),
        "norm_stats_sha256": norm_stats.sha256,
        "train_manifest_sha256": train_manifest_sha256,
        "val_manifest_sha256": val_manifest_sha256,
        "all_passed": all_passed,
        "train_batch_health": train_health,
        "val_batch_health": val_health,
        "dualsup_cac_cloud_parity_max_err": cloud_parity_err,
        "dualsup_cac_mask_parity_max_err": mask_parity_err,
        "cac_sequential_forward_loss": float(loss_cac.total.item()),
        "cac_grads_finite": grads_finite,
        "invalid_pixel_V0_isolation_test": iso_report,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cpu_verify_batch_report.json").write_text(text + "\n", encoding="utf-8")
    if not all_passed:
        raise SystemExit(1)


def run_train(args: argparse.Namespace) -> None:
    if args.group not in V72_GROUPS:
        raise ValueError(f"Unsupported group {args.group}")
    device = torch.device(args.device)
    if args.epochs < 1 or (args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs):
        raise ValueError("--epochs must be positive and --stop-after-epoch must be within the run")
    if (args.resume or args.stop_after_epoch is not None) and (args.max_steps is not None or args.non_deterministic):
        raise ValueError("Epoch-boundary restart and stop require deterministic, uncapped training")
    dual_validation = bool(args.monitor_val_manifest or args.select_val_manifest)
    if dual_validation and (
        not args.monitor_val_manifest or not args.select_val_manifest or args.val_manifest
        or args.epochs < 3 or args.synthetic_smoke or args.max_steps is not None
        or args.val_limit is not None or args.val_max_batches is not None
        or not args.norm_stats
    ):
        raise ValueError("Dual validation requires both manifests, frozen normalization, "
                         "at least three full epochs, and no legacy validation or step caps")
    if args.selection_smoke and not dual_validation:
        raise ValueError("--selection-smoke requires dual validation")
    if args.resume_smoke:
        if (dual_validation or args.synthetic_smoke or not args.norm_stats or args.epochs != 2
            or not args.train_manifest or not args.val_manifest or args.max_steps is not None
            or args.non_deterministic or args.val_limit is not None or args.val_max_batches is not None):
            raise ValueError("--resume-smoke requires two deterministic epochs with explicit small real manifests")
        train_ids = {row["sample_id"] for row in strict_rows(args.train_manifest, "train")}
        val_ids = {row["sample_id"] for row in strict_rows(args.val_manifest, "validation")}
        if len(train_ids) > 32 or len(val_ids) > 32 or not train_ids.isdisjoint(val_ids):
            raise ValueError("--resume-smoke requires disjoint real train and validation sets of at most 32 samples")
    if not dual_validation and not args.synthetic_smoke and not args.resume_smoke and args.max_steps is None:
        if (not args.val_manifest or args.val_limit is not None or args.val_max_batches is not None
            or len(strict_rows(args.val_manifest, "validation")) != VAL_FULL_COUNT):
            raise ValueError("Uncapped real training with --val-manifest requires full S0 validation")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but not available on this host")

    seed_everything(args.seed, deterministic=not args.non_deterministic)
    norm_stats = (
        NormStats.from_json(args.norm_stats) if args.norm_stats else NormStats.default_smoke()
    )
    ds_mode = dataset_mode_for_group(args.group)
    monitor_manifest = args.monitor_val_manifest or args.val_manifest
    selection_loader = None
    if dual_validation:
        selection_ds = selection_dataset(args, norm_stats)
        selection_loader = validation_loader(selection_ds, args, device)
        select_ids = {row["sample_id"]: row.get("npz_sha256") for row in selection_ds.rows}
        monitor_rows = strict_rows(monitor_manifest, "validation")
        if any(row["sample_id"] not in select_ids or row.get("npz_sha256") != select_ids[row["sample_id"]]
               for row in monitor_rows):
            raise ValueError("Monitoring samples must match the full selection manifest by ID and hash")

    if args.synthetic_smoke:
        train_ds = SyntheticForTyV72Dataset(
            args.synthetic_train_size, norm_stats, mode=ds_mode,
            train_seed=args.seed, epoch=1, augment_geom=True,
        )
        val_ds = SyntheticForTyV72Dataset(
            args.synthetic_val_size, norm_stats, mode="eval",
            eval_scene="S0", augment_geom=False, id_offset=950000,
        )
    else:
        if not args.train_manifest or not monitor_manifest:
            raise ValueError("Real training requires --train-manifest and a monitor validation manifest")
        if dual_validation:
            train_rows = strict_rows(args.train_manifest, "train")
            if any(row["sample_id"] in select_ids for row in train_rows):
                raise ValueError("Training and selection manifests have overlapping sample IDs")
        train_ds = ForTyV72Dataset(
            args.train_manifest, "train", norm_stats,
            data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
            storage=args.storage, scale_mode=args.scale_mode, mode=ds_mode,
            train_seed=args.seed, epoch=1, augment_geom=True,
            allow_test=False, verify_sha256=not args.skip_sha256_check,
            rand_cloud_v81=args.rand_cloud_v81,
            cov_min=args.cov_min, cov_max=args.cov_max,
            alpha_min=args.alpha_min, alpha_max=args.alpha_max,
            rand_cloud_mode=args.rand_cloud_mode,
        )
        val_ds = ForTyV72Dataset(
            monitor_manifest, "validation", norm_stats,
            data_root=args.data_root, s3_bucket=args.s3_bucket, s3_prefix=args.s3_prefix,
            storage=args.storage, scale_mode=args.scale_mode, mode="eval",
            eval_scene="S0", augment_geom=False,
            allow_test=False, verify_sha256=not args.skip_sha256_check, limit=args.val_limit,
        )

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and ((out_dir / "last.pt").exists() or
                            (dual_validation and any(p.is_file() and p.name != ".train.lock" for p in out_dir.iterdir()))):
        raise ValueError(f"Use a fresh output directory or --resume: {out_dir}")

    train_manifest_sha256 = (
        file_sha256(Path(args.train_manifest))
        if args.train_manifest and Path(args.train_manifest).is_file()
        else None
    )
    val_manifest_sha256 = file_sha256(monitor_manifest) if monitor_manifest else None
    net = build_forest_unet(args.base_channels)
    initial = initialization_hashes(net)
    net = net.to(device)
    provenance = {
        "git_commit": git_head_commit(), "cloud_haze_v2_sha256": require_frozen_cloud(),
        "norm_stats_sha256": norm_stats.sha256, "train_manifest_sha256": train_manifest_sha256,
        "val_manifest_sha256": val_manifest_sha256,
        "monitor_val_manifest_sha256": val_manifest_sha256,
        "select_val_manifest_sha256": (file_sha256(args.select_val_manifest) if dual_validation else None),
        "group": args.group, "seed": args.seed, "epochs": args.epochs, "planned_epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "lr_min": args.lr_min,
        "lr_warmup_epochs": args.lr_warmup_epochs, "kl_warmup_epochs": args.kl_warmup_epochs,
        "kl_warmup_mode": args.kl_warmup_mode, "precision": args.precision,
        "clean_bn": bool(args.clean_bn), "cloud_ce_weight": float(args.cloud_ce_weight),
        "kl_weight": float(args.kl_weight),
        "rand_cloud_v81": bool(args.rand_cloud_v81),
        "rand_cloud_mode": args.rand_cloud_mode,
        "rand_cov_range": [args.cov_min, args.cov_max],
        "rand_alpha_range": [args.alpha_min, args.alpha_max],
        "rand_cloud_seed_formula": (
            "alpha_i=U(alpha_min,alpha_max) via derived_seed('rand_alpha_v81',seed,epoch,sample_id); "
            "coverage=U(cov_min,cov_max) via derived_seed('train_cloud_params',seed,epoch,sample_id)"
        ) if args.rand_cloud_v81 else None,
        **initial,
        "training_config": {
            "batch_size": args.batch_size, "base_channels": args.base_channels, "precision": args.precision,
            "lr": args.lr, "lr_min": args.lr_min, "lr_warmup_epochs": args.lr_warmup_epochs,
            "weight_decay": args.weight_decay, "grad_clip_norm": args.grad_clip_norm,
            "kl_warmup_epochs": args.kl_warmup_epochs, "kl_warmup_mode": args.kl_warmup_mode,
            "clean_bn": bool(args.clean_bn), "cloud_ce_weight": float(args.cloud_ce_weight),
            "kl_weight": float(args.kl_weight),
            "rand_cloud_v81": bool(args.rand_cloud_v81),
            "rand_cloud_mode": args.rand_cloud_mode,
            "rand_cov_range": [args.cov_min, args.cov_max],
            "rand_alpha_range": [args.alpha_min, args.alpha_max],
            "scale_mode": args.scale_mode, "deterministic": not args.non_deterministic,
            "device": str(device), "workers": args.workers, "eval_batch_size": args.eval_batch_size,
            "storage": args.storage, "verify_sha256": not args.skip_sha256_check,
            "max_steps": args.max_steps, "val_limit": args.val_limit, "val_max_batches": args.val_max_batches,
            "synthetic_train_size": args.synthetic_train_size if args.synthetic_smoke else None,
            "synthetic_val_size": args.synthetic_val_size if args.synthetic_smoke else None,
        },
        "selection_scope": ("resume_smoke" if args.resume_smoke else
                            "timing_only" if args.max_steps is not None else "S0_last_three"),
        "purpose": ("synthetic" if args.synthetic_smoke else
                    "resume_smoke" if args.resume_smoke else
                    "interface_smoke" if args.selection_smoke else "research"),
    }
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    planned_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    warmup_steps = int(round(args.lr_warmup_epochs * steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(planned_steps, warmup_steps, args.lr, args.lr_min)
    )

    state = load_epoch_boundary(out_dir, provenance, steps_per_epoch) if args.resume else None
    if state is not None:
        if args.stop_after_epoch is not None and args.stop_after_epoch <= state["epoch"]:
            raise ValueError("--stop-after-epoch must be after the resumed checkpoint")
        net.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        print(json.dumps({
            "event": "resume_loaded", "loaded_epoch": state["epoch"], "next_epoch": state["epoch"] + 1,
            "global_step": state["global_step"], "lr": scheduler.get_last_lr(),
            "history_length": len(state["history"]), "provenance_verified": True,
            **{key: provenance[key] for key in ("train_manifest_sha256", "monitor_val_manifest_sha256",
                                               "norm_stats_sha256", "cloud_haze_v2_sha256",
                                               "initial_trunk_sha256")},
        }), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    wall_start = time.perf_counter()
    prior_timing = state["timing_seconds"] if state is not None else {}
    data_load_s = prior_timing.get("data_load_s", 0.0)
    compute_s = prior_timing.get("forward_backward_s", 0.0)
    val_s = prior_timing.get("monitor_validation_s", 0.0)
    select_s = prior_timing.get("selection_validation_s", 0.0)
    save_s = prior_timing.get("checkpoint_save_s", 0.0)
    global_step = state["global_step"] if state is not None else 0
    history = state["history"] if state is not None else []
    selection_candidates = state["selection_candidates"] if state is not None else []
    start_epoch = state["epoch"] if state is not None else 0
    prior_peak_allocated = (state or {}).get("peak_vram_allocated_mb", 0.0)
    prior_peak_reserved = (state or {}).get("peak_vram_reserved_mb", 0.0)
    del state
    best_any_score = -float("inf")

    def boundary_state():
        peak_allocated = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
        peak_reserved = torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.0
        return {
            "epoch_boundary_version": 1 if args.max_steps is None else None,
            "history": history, "selection_candidates": selection_candidates,
            "timing_seconds": {
                "data_load_s": data_load_s,
                "forward_backward_s": compute_s,
                "validation_s": val_s + select_s,
                "monitor_validation_s": val_s,
                "selection_validation_s": select_s,
                "checkpoint_save_s": save_s,
                "total_wall_s": prior_timing.get("total_wall_s", 0.0) + (time.perf_counter() - wall_start),
                "sec_per_step_compute": compute_s / max(1, global_step),
                "sec_per_step_total": (data_load_s + compute_s) / max(1, global_step),
            },
            "peak_vram_allocated_mb": max(peak_allocated, prior_peak_allocated),
            "peak_vram_reserved_mb": max(peak_reserved, prior_peak_reserved),
        }

    for epoch in range(start_epoch + 1, args.epochs + 1):
        seed_everything(args.seed + epoch, deterministic=not args.non_deterministic)
        train_loader = training_loader(train_ds, epoch, args.seed, args.batch_size, args.workers,
                                       pin_memory=device.type == "cuda")
        val_loader = validation_loader(val_ds, args, device)

        net.train()
        epoch_loss_sum = 0.0
        epoch_steps = 0
        weight_stats = {}
        t_iter_start = time.perf_counter()

        for batch in train_loader:
            t_loaded = time.perf_counter()
            data_load_s += t_loaded - t_iter_start

            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            if int(valid_mask.sum().item()) == 0:
                t_iter_start = time.perf_counter()
                continue

            target = batch["target"].to(device, non_blocking=True)
            x_clean = flatten_s2(batch["s2_clean"].to(device, non_blocking=True))
            is_dual = args.group in DUAL_VIEW_GROUPS

            t_comp_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            use_amp = (device.type == "cuda" and args.precision == "bfloat16")
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                # MANDATORY: sequential clean -> cloud forward (NEVER concat 2B!)
                logits_clean = net(x_clean).float()
                logits_cloud = None
                soft_mask = None
                if is_dual:
                    x_cloud = flatten_s2(batch["s2_cloud"].to(device, non_blocking=True))
                    if args.clean_bn:
                        with clean_bn_cloud_forward(net):
                            logits_cloud = net(x_cloud).float()
                    else:
                        logits_cloud = net(x_cloud).float()
                    soft_mask = batch["soft_mask"].to(device, non_blocking=True)

                e_prog = (
                    float(epoch)
                    if args.kl_warmup_mode == "epoch"
                    else float(global_step + 1) / float(steps_per_epoch)
                )
                bd = compute_v72_loss(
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
                )

            merge_per_class_weight_stats(weight_stats, bd)
            if not bool(torch.isfinite(bd.total)):
                raise ValueError(f"Non-finite loss at epoch={epoch} step={global_step + 1}")
            bd.total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            compute_s += time.perf_counter() - t_comp_start

            global_step += 1
            epoch_steps += 1
            epoch_loss_sum += float(bd.total.item())

            if args.log_every > 0 and (global_step % args.log_every == 0):
                print(
                    json.dumps(
                        {
                            "group": args.group,
                            "seed": args.seed,
                            "epoch": epoch,
                            "step": global_step,
                            "loss": round(float(bd.total.item()), 6),
                            "ce_clean": round(bd.ce_clean, 6),
                            "ce_cloud": round(bd.ce_cloud, 6),
                            "aux": round(bd.aux_term, 6),
                            "eta": round(bd.eta, 4),
                            "lr": optimizer.param_groups[0]["lr"],
                        }
                    ),
                    flush=True,
                )

            if args.max_steps is not None and global_step >= args.max_steps:
                break
            t_iter_start = time.perf_counter()

        # Validation on clean S0
        t_val_start = time.perf_counter()
        val_res = evaluate_clean(net, val_loader, device, max_batches=args.val_max_batches)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_s += time.perf_counter() - t_val_start

        val_f1 = val_res["metrics"]["forest_macro_f1"]
        score = float(val_f1) if val_f1 is not None else -float("inf")
        select_res = None
        in_last3 = not args.resume_smoke and args.max_steps is None and epoch > args.epochs - 3
        if selection_loader is not None and in_last3:
            t_select = time.perf_counter()
            select_res = score_selection(net, selection_loader, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            select_s += time.perf_counter() - t_select

        t_save_start = time.perf_counter()
        payload = {
            "format_version": "v7.2",
            "model_version": MODEL_VERSION,
            "model_config": net.config(),
            "state_dict": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "group": args.group,
            "seed": args.seed,
            "epoch": epoch,
            "global_step": global_step,
            "val_clean": val_res,
            "provenance": provenance,
        }
        # §4.3 selection: pick unique checkpoint from final 3 epochs on val clean (ties -> earlier)
        if in_last3:
            candidate_result = select_res if select_res is not None else val_res
            path = out_dir / f"epoch_{epoch}.pt"
            payload["val_select_clean"] = candidate_result
            atomic_torch_save(payload, path)
            selection_candidates.append({**selection_row(path, epoch, candidate_result), "path": path.name})
        elif args.max_steps is not None and score > best_any_score:
            best_any_score = score
            atomic_torch_save(payload, out_dir / "best.pt")
        save_s += time.perf_counter() - t_save_start

        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "steps_in_epoch": epoch_steps,
                "mean_loss": epoch_loss_sum / max(1, epoch_steps),
                "lr": scheduler.get_last_lr()[0],
                "val_forest_macro_f1": val_f1,
                "val_miou": val_res["metrics"]["miou"],
                "select_s0_forest_macro_f1": (select_res["metrics"]["forest_macro_f1"]
                                               if select_res is not None else None),
                "per_class_mean_weight": summarize_per_class_weight_stats(weight_stats),
                "per_class_weight_hist": summarize_per_class_weight_hist(weight_stats),
                "weight_hist_bins": list(WEIGHT_HIST_BINS),
            }
        )
        timing_completed = args.max_steps is not None and global_step >= args.max_steps
        if epoch == args.epochs or epoch == args.stop_after_epoch or timing_completed:
            break
        payload.update(boundary_state())
        t_save_start = time.perf_counter()
        atomic_torch_save(payload, out_dir / "last.pt")
        save_s += time.perf_counter() - t_save_start

    selection = {}
    completed = epoch == args.epochs or timing_completed
    if completed and not args.resume_smoke and args.max_steps is None:
        t_save_start = time.perf_counter()
        selection = sign_selection(out_dir, selection_candidates, args.epochs)
        save_s += time.perf_counter() - t_save_start
    payload.update(boundary_state())
    payload["training_completed"] = completed
    payload.update(selection)
    summary = {
        "protocol_version": "P1-v7.2",
        **provenance,
        "group": args.group,
        "seed": args.seed,
        "device": str(device),
        "precision": args.precision,
        "batch_size": args.batch_size,
        "training_completed": completed,
        "last_completed_epoch": epoch,
        "steps_completed": global_step,
        "timing_seconds": payload["timing_seconds"],
        "peak_vram_allocated_mb": round(payload["peak_vram_allocated_mb"], 2),
        "peak_vram_reserved_mb": round(payload["peak_vram_reserved_mb"], 2),
        "selected_last3_epoch": None,
        "best_pt_sha256": (file_sha256(out_dir / "best.pt")
                           if args.max_steps is not None and (out_dir / "best.pt").is_file() else None),
        "weight_hist_bins": list(WEIGHT_HIST_BINS),
        "history": history,
        **selection,
    }
    # Commit the terminal boundary only after its best.pt and summary have been published.
    summary_tmp = out_dir / "run_summary.tmp"
    try:
        write_json(summary_tmp, summary)
        os.replace(summary_tmp, out_dir / "run_summary.json")
    finally:
        summary_tmp.unlink(missing_ok=True)
    atomic_torch_save(payload, out_dir / "last.pt")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", default="CAC", choices=V72_GROUPS)
    p.add_argument("--seed", type=int, default=20261113)
    p.add_argument("--output", required=True, help="Output directory for checkpoints & reports")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--base-channels", type=int, default=16)

    # Data & S3 / manifest options (aligned to Ruan's v72-staging tar+npz layout)
    p.add_argument("--train-manifest", default=None)
    p.add_argument("--val-manifest", default=None)
    p.add_argument("--monitor-val-manifest", type=Path, help="Validation subset for per-epoch monitoring")
    p.add_argument("--select-val-manifest", type=Path, help="Full validation manifest for final-three S0 selection")
    p.add_argument("--select-checkpoints", type=Path, nargs=3, metavar="CHECKPOINT",
                   help="Recompute last-three selection offline with three saved candidates")
    p.add_argument("--selection-smoke", action="store_true",
                   help="Allow a small selection manifest on CPU, yielding interface-smoke weights only")
    p.add_argument("--norm-stats", default=None, help="Path to frozen train-only norm_stats.json")
    p.add_argument("--data-root", default=None, help="Local directory for extracted npz or local tar shards")
    p.add_argument("--s3-bucket", default=None, help="S3 bucket name hosting archive_key tar shards")
    p.add_argument("--s3-prefix", default=None, help="Optional S3 URI prefix e.g. s3://bucket")
    p.add_argument("--storage", choices=("auto", "tar_npz", "npz", "tfrecord"), default="auto")
    p.add_argument("--scale-mode", choices=("reflectance", "dn"), default="reflectance")
    p.add_argument("--skip-sha256-check", action="store_true", help="Skip per-read npz_sha256 after initial staging check")

    # Training schedule (v7.2 §4.3 defaults)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--lr-warmup-epochs", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip-norm", type=float, default=10.0)
    p.add_argument("--kl-warmup-epochs", type=float, default=2.0)
    p.add_argument("--kl-warmup-mode", choices=("epoch", "step"), default="epoch")
    p.add_argument("--clean-bn", action="store_true",
                   help="Step 2C-1 Clean-BN: set BN momentum=0.0 during x_cloud forward while keeping bn.train()")
    p.add_argument("--cloud-ce-weight", type=float, default=1.0,
                   help="Step 2C-1 cloud-view CE weight alpha (default 1.0)")
    p.add_argument("--kl-weight", type=float, default=1.0,
                   help="Step 2C-1 KL consistency weight lambda (default 1.0)")
    # v8.1 continuous random cloud concentration (default OFF; cloud_haze_v2.py unchanged)
    p.add_argument("--rand-cloud-v81", action="store_true",
                   help="Enable v8.1 per-sample uniform coverage/alpha cloud sampling")
    p.add_argument("--rand-cloud-mode", choices=("sample",), default="sample",
                   help="v8.1 sampling granularity (currently per-sample)")
    p.add_argument("--cov-min", type=float, default=0.10)
    p.add_argument("--cov-max", type=float, default=0.70)
    p.add_argument("--alpha-min", type=float, default=0.35)
    p.add_argument("--alpha-max", type=float, default=0.85)
    p.add_argument("--non-deterministic", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from the output directory's last.pt")
    p.add_argument("--resume-smoke", action="store_true", help="Two real-data epochs, at most 32 samples per split, without selection")
    p.add_argument("--stop-after-epoch", type=int, help="Stop at this boundary without shortening the schedule")

    # Step 1 verification & 200-step benchmark controls
    p.add_argument("--cpu-verify-batch", action="store_true", help="Run Step 1 CPU batch & V==0 gate")
    p.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps (e.g. 200 for Step 1)")
    p.add_argument("--val-limit", type=int, default=None, help="Limit validation samples (e.g. 2000)")
    p.add_argument("--val-max-batches", type=int, default=None)
    p.add_argument("--log-every", type=int, default=20)

    # Offline synthetic unit-test mode
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--synthetic-train-size", type=int, default=64)
    p.add_argument("--synthetic-val-size", type=int, default=16)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if (args.resume or args.stop_after_epoch is not None) and (args.cpu_verify_batch or args.select_checkpoints):
        parser.error("--resume and --stop-after-epoch apply only to training")
    require_frozen_cloud()
    if args.cpu_verify_batch:
        run_cpu_verify_batch(args)
    else:
        out = Path(args.output).resolve()
        out.mkdir(parents=True, exist_ok=True)
        with FileLock(out / ".train.lock", timeout=0):
            if args.select_checkpoints:
                offline_select(args)
            else:
                run_train(args)


if __name__ == "__main__":
    main()
