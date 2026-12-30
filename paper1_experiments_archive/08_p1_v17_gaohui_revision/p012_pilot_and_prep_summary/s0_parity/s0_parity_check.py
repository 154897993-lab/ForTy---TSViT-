#!/usr/bin/env python3
"""Stage A-2: 37-point 00109 S0 dual-path parity check on Seoul Spot.

Paths:
  A: original frozen evaluation entry primitives (v72_eval_common validation_data /
     evaluation_loader / load_checkpoint / infer + eval_v72.cloud_batch(S0) /
     prediction_arrays / v72_metrics.Metrics), i.e. the S0 branch of eval_v72.py
     and eval_ar_v72.py (which is identical for S0: batch["s2_clean"]).
  B: independent P0-12 batch wrapper reading the frozen decoded S0 npz directly and
     using forty_adapter.flatten_s2 / decode_predictions + ForestUNet batch forward.

Hard safety guard: cloud_haze_v2.apply_eval_scene / apply_training_cloud are replaced
with raising stubs before any model/data code runs; only S0 (clean) is evaluated.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

ROOT = pathlib.Path("/opt/dlami/nvme/p012_00109")
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cloud_haze_v2 as cloud  # noqa: E402
import eval_v72  # noqa: E402
import eval_ar_v72  # noqa: E402
import forest_unet  # noqa: E402
import forty_adapter  # noqa: E402
import metrics_reference  # noqa: E402
import v72_data  # noqa: E402
import v72_eval_common  # noqa: E402
import v72_metrics  # noqa: E402

FROZEN_S0 = ROOT / "runs/a1_00109_20261229T1125Z_e8392f4c435d/work/s0"
NEW_S0 = ROOT / "runs/a15_00109_20261229T1430Z_e8392f4c435d/work/s0"
MANIFEST37 = ROOT / "inputs/manifest37.csv"
NORM_STATS = ROOT / "inputs/norm_stats.json"
WEIGHTS = ROOT / "weights"
OUT = ROOT / "s0_parity"
STAGED = OUT / "staged37"
STAGED_MANIFEST = STAGED / "parity_manifest.csv"
BATCH_SIZE = 8
ATOL = 1e-5
RTOL = 1e-5
CLOUD_SHA_EXPECTED = "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da"

MODEL_ROWS = [
    ("A13", "Clear-Only", "A13.pt", "clean", "A"),
    ("A14", "Clear-Only", "A14.pt", "clean", "A"),
    ("A15", "Clear-Only", "A15.pt", "clean", "A"),
    ("DualSup13", "DualSup", "DualSup13.pt", "clean", "DualSup"),
    ("DualSup14", "DualSup", "DualSup14.pt", "clean", "DualSup"),
    ("DualSup15", "DualSup", "DualSup15.pt", "clean", "DualSup"),
    ("CACstar13", "CAC", "CACstar13.pt", "clean", "CAC"),
    ("CACstar14", "CAC", "CACstar14.pt", "clean", "CAC"),
    ("CACstar15", "CAC", "CACstar15.pt", "clean", "CAC"),
    ("A+R_A13", "Oracle-Median (A+R)", "A13.pt", "ar", "A"),
    ("A+R_A14", "Oracle-Median (A+R)", "A14.pt", "ar", "A"),
    ("A+R_A15", "Oracle-Median (A+R)", "A15.pt", "ar", "A"),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def guard_cloud():
    """Forbid any real/planted cloud generation or inference in this script."""
    def _forbid(*args, **kwargs):
        raise RuntimeError("FORBIDDEN: real cloud inference/generation called in S0 parity check")
    cloud.apply_eval_scene = _forbid
    cloud.apply_training_cloud = _forbid
    if hasattr(cloud, "sample_training_cloud_params"):
        cloud.sample_training_cloud_params = _forbid


def load_manifest_rows():
    with MANIFEST37.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 37:
        raise ValueError(f"manifest37 expected 37 rows, got {len(rows)}")
    return rows


def build_staging(manifest_rows):
    STAGED.mkdir(parents=True, exist_ok=True)
    staged_rows = []
    s0_sha = {}
    for r in manifest_rows:
        sid = int(r["sample_id"])
        p_old = FROZEN_S0 / f"{sid}.npz"
        p_new = NEW_S0 / f"{sid}.npz"
        if not p_old.is_file() or not p_new.is_file():
            raise FileNotFoundError(f"missing frozen S0 npz for {sid}")
        h_old, h_new = sha256_file(p_old), sha256_file(p_new)
        if h_old != h_new:
            raise ValueError(f"old/new S0 npz differ for {sid}: {h_old} vs {h_new}")
        s0_sha[sid] = h_old
        with np.load(p_old, allow_pickle=False) as z:
            rho = np.asarray(z["rho"], dtype=np.float32)
            obs = np.asarray(z["O"], dtype=bool)
            label = np.asarray(z["label"])
            valid = np.asarray(z["V"], dtype=bool)
            rec_sid = int(np.asarray(z["sample_id"]).item())
            seasons = [str(x) for x in z["season_order"].tolist()]
            geo_key = str(z["geo_key"].item())
        if rec_sid != sid:
            raise ValueError(f"sample_id mismatch in {p_old}: {rec_sid} vs {sid}")
        if rho.shape != (4, 128, 128, 10) or obs.shape != (4, 128, 128, 10) or label.shape != (128, 128):
            raise ValueError(f"unexpected S0 shapes for {sid}: rho={rho.shape} O={obs.shape} label={label.shape}")
        if seasons != ["DJF", "MAM", "JJA", "SON"]:
            raise ValueError(f"season_order mismatch for {sid}: {seasons}")
        expected_v = (label != 0) & obs.any(axis=(0, 3))
        if not np.array_equal(valid, expected_v):
            raise ValueError(f"decoded V != (label!=0 & O.any) for {sid}")
        if not np.isfinite(rho).all():
            raise ValueError(f"non-finite rho for {sid}")
        out_p = STAGED / f"{sid}.npz"
        np.savez(out_p, sample_id=np.int64(sid), s2=rho, labels=label,
                 observation_mask=obs, valid_pixel_mask=valid)
        raw = out_p.read_bytes()
        staged_rows.append({
            "sample_id": sid,
            "split": "validation",
            "block_id": r["block_id"],
            "npz_path": str(out_p),
            "npz_bytes": len(raw),
            "npz_sha256": sha256_bytes(raw),
        })
    fields = ["sample_id", "split", "block_id", "npz_path", "npz_bytes", "npz_sha256"]
    with STAGED_MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(staged_rows)
    return staged_rows, s0_sha


def make_path_a_args():
    return argparse.Namespace(
        val_manifest=STAGED_MANIFEST,
        data_root=STAGED,
        norm_stats=NORM_STATS,
        storage="npz",
        scale_mode="reflectance",
        batch_size=BATCH_SIZE,
        workers=0,
        device="cuda",
        skip_sha256_check=False,
    )


def run_path_a(model_row, expected_norm_sha, expected_cloud_sha):
    model, family, ckpt_file, variant, expected_group = model_row
    args = make_path_a_args()
    # Original frozen validation data path (also checks frozen cloud_haze_v2 SHA).
    norm, dataset, blocks = v72_eval_common.validation_data(args)
    if norm.sha256 != expected_norm_sha:
        raise ValueError("norm hash mismatch in path A")
    if v72_eval_common.require_frozen_cloud() != expected_cloud_sha:
        raise ValueError("cloud engine hash mismatch in path A")
    ckpt_path = WEIGHTS / ckpt_file
    net, ckpt = v72_eval_common.load_checkpoint(
        ckpt_path, norm.sha256, group=("A" if variant == "ar" else None))
    if ckpt.get("group") != expected_group:
        raise ValueError(f"{model}: checkpoint group {ckpt.get('group')} != {expected_group}")
    if ckpt.get("seed") != int(expected_norm_seed(model)):
        raise ValueError(f"{model}: checkpoint seed mismatch")
    device = torch.device("cuda")
    net.to(device)
    net.eval()
    metrics = v72_metrics.Metrics()
    order, views, optics, logits_list, preds, confs, labels, valids = [], [], [], [], [], [], [], []
    with torch.inference_mode():
        for batch in v72_eval_common.evaluation_loader(dataset, args):
            ids = batch["id"].tolist()
            label = batch["label_raw"].numpy()
            valid = batch["valid_mask"].numpy()
            # eval_v72.cloud_batch(scene="S0") returns batch["s2_clean"] without cloud;
            # eval_ar_v72.evaluate uses the same batch["s2_clean"] branch for S0.
            view = eval_v72.cloud_batch(batch, norm, "S0", None)
            if variant == "ar" and not torch.equal(view, batch["s2_clean"]):
                raise RuntimeError("A+R S0 branch view mismatch")
            optical = forty_adapter.flatten_s2(torch.as_tensor(view)).contiguous()
            logits = v72_eval_common.infer(net, view, device)
            pred, conf = eval_v72.prediction_arrays(logits)
            for i, sid in enumerate(ids):
                metrics.add(pred[i], label[i], valid[i], conf[i], blocks[sid])
            order.extend([int(x) for x in ids])
            views.append(view.detach().cpu().numpy().astype(np.float32, copy=True))
            optics.append(optical.numpy().astype(np.float32, copy=True))
            logits_list.append(logits.detach().cpu().numpy().astype(np.float32, copy=True))
            preds.append(pred.astype(np.int16))
            confs.append(conf.astype(np.float32))
            labels.append(label.astype(np.uint8))
            valids.append(valid.astype(bool))
    report = metrics.report()
    return {
        "order": order,
        "views": np.concatenate(views, axis=0),
        "optics": np.concatenate(optics, axis=0),
        "logits": np.concatenate(logits_list, axis=0),
        "preds": np.concatenate(preds, axis=0),
        "confs": np.concatenate(confs, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "valids": np.concatenate(valids, axis=0),
        "report": report,
        "checkpoint_group": ckpt.get("group"),
        "checkpoint_seed": int(ckpt.get("seed")),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


def expected_norm_seed(model):
    # set for record assertions; seeds come from weights_verified.json in main and stored globally
    return GLOBAL_SEEDS[model]


def load_norm_stats_independent():
    digest = sha256_file(NORM_STATS)
    raw = json.loads(NORM_STATS.read_text(encoding="utf-8-sig"))
    mean = np.asarray(raw["mean"], dtype=np.float32).reshape(4, 1, 1, 10)
    std = np.asarray(raw["std"], dtype=np.float32).reshape(4, 1, 1, 10)
    if raw.get("split") != "train":
        raise ValueError("norm stats split must be train")
    if list(raw.get("band_order")) != list(forty_adapter.BANDS):
        raise ValueError("norm band order mismatch")
    if list(raw.get("season_order")) != list(forty_adapter.SEASONS):
        raise ValueError("norm season order mismatch")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("invalid norm stats values")
    return mean, std, digest, raw


def standardize_independent(x_reflectance, obs_mask, mean, std):
    x = np.asarray(x_reflectance, dtype=np.float32)
    o = np.broadcast_to(np.asarray(obs_mask, dtype=bool), x.shape)
    z = (x - mean) / std
    z = np.where(o, z, 0.0).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("non-finite standardized tensor")
    return z


def run_path_b(model_row, manifest_rows, mean, std, expected_norm_sha, expected_cloud_sha):
    model, family, ckpt_file, variant, expected_group = model_row
    ckpt_path = WEIGHTS / ckpt_file
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ck.get("format_version") != "v7.2" or ck.get("model_version") != forest_unet.MODEL_VERSION:
        raise ValueError(f"{model}: not v7.2 ForestUNet checkpoint")
    prov = ck.get("provenance", {})
    if prov.get("cloud_haze_v2_sha256") != expected_cloud_sha:
        raise ValueError(f"{model}: checkpoint cloud hash mismatch")
    if prov.get("norm_stats_sha256") != expected_norm_sha:
        raise ValueError(f"{model}: checkpoint norm hash mismatch")
    if ck.get("group") != expected_group:
        raise ValueError(f"{model}: checkpoint group {ck.get('group')} != {expected_group}")
    if int(ck.get("seed")) != GLOBAL_SEEDS[model]:
        raise ValueError(f"{model}: checkpoint seed mismatch")
    cfg = ck["model_config"]
    net = forest_unet.ForestUNet(in_channels=40, num_classes=8,
                                 base_channels=cfg["base_channels"], use_edge=False)
    if net.config() != cfg:
        raise ValueError(f"{model}: model config mismatch")
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    device = torch.device("cuda")
    net.to(device)

    z_list, preds, confs, labels, valids, order = [], [], [], [], [], []
    for r in manifest_rows:
        sid = int(r["sample_id"])
        with np.load(FROZEN_S0 / f"{sid}.npz", allow_pickle=False) as z:
            rho = np.asarray(z["rho"], dtype=np.float32)
            obs = np.asarray(z["O"], dtype=bool)
            label = np.asarray(z["label"])
            valid = np.asarray(z["V"], dtype=bool)
            rec_sid = int(np.asarray(z["sample_id"]).item())
        if rec_sid != sid:
            raise ValueError(f"path B sample_id mismatch {rec_sid} vs {sid}")
        if variant == "ar":
            # Exercise eval_ar_v72.restore_cloudy_ref on S0 with an all-clear (zero) cloud mask;
            # the oracle-median recovery is identity on S0 clean observations.
            zero_mask = np.zeros((4, 128, 128), dtype=bool)
            x_ref = eval_ar_v72.restore_cloudy_ref(rho, zero_mask, obs).astype(np.float32)
        else:
            x_ref = np.where(obs, rho, np.float32(0.0)).astype(np.float32)
        z_arr = standardize_independent(x_ref, obs, mean, std)
        z_list.append(z_arr)
        labels.append(label.astype(np.uint8))
        valids.append(valid.astype(bool))
        order.append(sid)
    z_batch = np.stack(z_list, axis=0).astype(np.float32)
    optics_list, logits_list = [], []
    with torch.inference_mode():
        for start in range(0, len(z_list), BATCH_SIZE):
            zb = z_batch[start:start + BATCH_SIZE]
            opt_cpu = forty_adapter.flatten_s2(torch.from_numpy(zb)).contiguous()
            logits = net(opt_cpu.to(device))
            if not bool(torch.isfinite(logits).all()):
                raise ValueError(f"{model}: non-finite path B logits")
            logits_cpu = logits.detach().cpu()
            pred_idx = logits_cpu.argmax(dim=1)
            pred_raw = forty_adapter.decode_predictions(pred_idx).numpy().astype(np.int16)
            conf = logits_cpu.softmax(dim=1).max(dim=1).values.numpy().astype(np.float32)
            optics_list.append(opt_cpu.numpy().astype(np.float32, copy=True))
            logits_list.append(logits_cpu.numpy().astype(np.float32, copy=True))
            preds.append(pred_raw)
            confs.append(conf)
    optics = np.concatenate(optics_list, axis=0)
    logits = np.concatenate(logits_list, axis=0)
    preds = np.concatenate(preds, axis=0)
    confs = np.concatenate(confs, axis=0)
    label_all = np.stack(labels, axis=0).astype(np.int64)
    valid_all = np.stack(valids, axis=0).astype(bool)
    cm = np.bincount(9 * label_all[valid_all] + preds[valid_all].astype(np.int64),
                     minlength=81).reshape(9, 9).astype(np.int64)
    # Apply the same official metric summarizer to path B's independently summed
    # 9x9 confusion matrix (float64 summation order matches path A exactly).
    cm_summary = metrics_reference.summarize(torch.as_tensor(cm))
    forest_f1 = cm_summary["forest_macro_f1"]
    miou = cm_summary["miou"]
    f1_values = cm_summary["f1"]
    return {
        "order": order,
        "z": z_batch,
        "optics": optics,
        "logits": logits,
        "preds": preds,
        "confs": confs,
        "labels": label_all.astype(np.uint8),
        "valids": valid_all,
        "confusion": cm,
        "forest_macro_f1": forest_f1,
        "miou": miou,
        "class_f1": f1_values,
        "checkpoint_group": ck.get("group"),
        "checkpoint_seed": int(ck.get("seed")),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


GLOBAL_SEEDS = {}


def compare_paths(model_row, a, b):
    model, family, ckpt_file, variant, expected_group = model_row
    if a["order"] != b["order"]:
        raise ValueError(f"{model}: sample order differs")
    valid = a["valids"]
    labels = a["labels"]
    # 1. input tensors
    z_diff = float(np.max(np.abs(a["views"] - b["z"])))
    z_bitwise = bool(np.array_equal(a["views"], b["z"]))
    z_sha_equal = sha256_bytes(a["views"].tobytes(order="C")) == sha256_bytes(b["z"].tobytes(order="C"))
    opt_diff = float(np.max(np.abs(a["optics"] - b["optics"])))
    opt_bitwise = bool(np.array_equal(a["optics"], b["optics"]))
    opt_sha_equal = sha256_bytes(a["optics"].tobytes(order="C")) == sha256_bytes(b["optics"].tobytes(order="C"))
    # 2. logits
    logits_diff = float(np.max(np.abs(a["logits"] - b["logits"])))
    logits_allclose_np = bool(np.allclose(a["logits"], b["logits"], atol=ATOL, rtol=RTOL))
    logits_allclose_torch = bool(torch.allclose(torch.from_numpy(a["logits"]), torch.from_numpy(b["logits"]),
                                                atol=ATOL, rtol=RTOL))
    # 3. argmax / decoded predictions
    argmax_a = a["logits"].argmax(axis=1)
    argmax_b = b["logits"].argmax(axis=1)
    argmax_diff_total = int(np.count_nonzero(argmax_a != argmax_b))
    argmax_diff_valid = int(np.count_nonzero((argmax_a != argmax_b) & valid))
    pred_diff_total = int(np.count_nonzero(a["preds"] != b["preds"]))
    pred_diff_valid = int(np.count_nonzero((a["preds"] != b["preds"]) & valid))
    conf_diff = float(np.max(np.abs(a["confs"] - b["confs"])))
    # 4. confusion & metrics
    cm_a = np.asarray(a["report"]["confusion"], dtype=np.int64)
    cm_b = np.asarray(b["confusion"], dtype=np.int64)
    confusion_equal = bool(np.array_equal(cm_a, cm_b))
    f1_a = float(a["report"]["forest_macro_f1"])
    f1_b = float(b["forest_macro_f1"])
    miou_a = float(a["report"]["miou"])
    miou_b = float(b["miou"])
    f1_abs_diff = abs(f1_a - f1_b)
    miou_abs_diff = abs(miou_a - miou_b)
    valid_pixels = int(cm_a[1:, 1:].sum() + cm_a[1:, 0].sum())  # sum of truth rows 1..8
    expected_support = [134500, 56858, 25530, 191230, 32152, 33705, 0, 31458]
    support_actual = [int(x) for x in cm_a[1:, :].sum(1).tolist()]
    support_ok = support_actual == expected_support
    forest_classes_ok = all(support_actual[i] > 0 for i in range(3))
    pass_ = bool(
        z_bitwise and z_diff == 0.0 and z_sha_equal and
        opt_bitwise and opt_diff == 0.0 and opt_sha_equal and
        logits_allclose_np and logits_allclose_torch and
        argmax_diff_total == 0 and argmax_diff_valid == 0 and
        pred_diff_total == 0 and pred_diff_valid == 0 and
        confusion_equal and f1_abs_diff == 0.0 and miou_abs_diff == 0.0 and
        support_ok and forest_classes_ok and valid_pixels == 505433
    )
    return {
        "model": model,
        "family": family,
        "checkpoint_file": ckpt_file,
        "checkpoint_sha256": b["checkpoint_sha256"],
        "seed": b["checkpoint_seed"],
        "variant": variant,
        "path_a_entry": "eval_v72.cloud_batch(S0)+v72_eval_common.infer+eval_v72.prediction_arrays+v72_metrics.Metrics",
        "path_b_entry": "frozen decoded npz + forty_adapter.flatten_s2/decode_predictions + ForestUNet batch forward",
        "n_samples": len(a["order"]),
        "valid_pixels": valid_pixels,
        "support_actual": support_actual,
        "support_expected": expected_support,
        "support_ok": support_ok,
        "input_z_max_abs_diff": z_diff,
        "input_z_bitwise_equal": z_bitwise,
        "input_z_sha256_equal": z_sha_equal,
        "input_z_sha256_path_a": sha256_bytes(a["views"].tobytes(order="C")),
        "input_z_sha256_path_b": sha256_bytes(b["z"].tobytes(order="C")),
        "input_optical_max_abs_diff": opt_diff,
        "input_optical_bitwise_equal": opt_bitwise,
        "input_optical_sha256_equal": opt_sha_equal,
        "input_optical_sha256_path_a": sha256_bytes(a["optics"].tobytes(order="C")),
        "input_optical_sha256_path_b": sha256_bytes(b["optics"].tobytes(order="C")),
        "logits_max_abs_diff": logits_diff,
        "logits_allclose_atol1e_5_rtol1e_5_numpy": logits_allclose_np,
        "logits_allclose_atol1e_5_rtol1e_5_torch": logits_allclose_torch,
        "argmax_diff_pixels_total": argmax_diff_total,
        "argmax_diff_pixels_valid": argmax_diff_valid,
        "pred_raw_diff_pixels_total": pred_diff_total,
        "pred_raw_diff_pixels_valid": pred_diff_valid,
        "confidence_max_abs_diff": conf_diff,
        "confusion_equal": confusion_equal,
        "confusion_path_a": cm_a.tolist(),
        "confusion_path_b": cm_b.tolist(),
        "forest_macro_f1_path_a": f1_a,
        "forest_macro_f1_path_b": f1_b,
        "forest_macro_f1_abs_diff": f1_abs_diff,
        "miou_path_a": miou_a,
        "miou_path_b": miou_b,
        "miou_abs_diff": miou_abs_diff,
        "ece_path_a": a["report"].get("ece"),
        "class_f1_path_a": [a["report"]["classes"][c]["f1"] for c in forty_adapter.CLASS_NAMES],
        "class_f1_path_b": b["class_f1"],
        "pass": pass_,
    }


def sanity_check(per_model):
    # 37-point S0 plausibility: finite metrics, exact valid pixels, class support exact,
    # no class collapse, and forest macro-F1 in a broad plausible band for ForTy forest.
    anomalies = []
    for r in per_model:
        if not r["pass"]:
            anomalies.append(f"{r['model']}: parity pass=False")
        for key in ("forest_macro_f1_path_a", "forest_macro_f1_path_b"):
            v = r[key]
            if v is None or not math.isfinite(v):
                anomalies.append(f"{r['model']}: {key} non-finite")
            elif not (0.30 <= v <= 0.95):
                anomalies.append(f"{r['model']}: {key}={v:.4f} outside broad plausible band [0.30,0.95]")
        if r["valid_pixels"] != 505433:
            anomalies.append(f"{r['model']}: valid_pixels={r['valid_pixels']} != 505433")
        if not r["support_ok"]:
            anomalies.append(f"{r['model']}: class support mismatch {r['support_actual']}")
    return {"anomalies": anomalies, "n_anomalies": len(anomalies), "passed": len(anomalies) == 0}


def main():
    global GLOBAL_SEEDS
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    guard_cloud()
    manifest_rows = load_manifest_rows()
    verified = json.loads((WEIGHTS / "weights_verified.json").read_text(encoding="utf-8"))
    GLOBAL_SEEDS = {w["model"]: int(w["seed"]) for w in verified["weights"]}
    for r in MODEL_ROWS:
        m = r[0]
        base = r[2].replace(".pt", "")
        if m.startswith("A+R_"):
            base = base.split("_")[1] if "_" in base else base
        # A+R_A13 uses A13 checkpoint and A13 seed
        seed_key = base if base in GLOBAL_SEEDS else m
        GLOBAL_SEEDS[m] = GLOBAL_SEEDS[seed_key]
    # verify all 9 weight SHA-256 on disk against verified JSON
    for w in verified["weights"]:
        p = WEIGHTS / f"{w['model']}.pt"
        if sha256_file(p) != w["sha256"]:
            raise ValueError(f"remote weight SHA mismatch: {w['model']}")
        if not w["match_expected"]:
            raise ValueError(f"weight not verified: {w['model']}")
    mean, std, norm_sha, _ = load_norm_stats_independent()
    if norm_sha != verified["weights"][0]["frozen_norm_stats_sha256"]:
        raise ValueError("norm stats SHA differs from frozen manifest")
    if cloud.source_sha256() != CLOUD_SHA_EXPECTED:
        raise ValueError("frozen cloud_haze_v2 SHA mismatch")
    staged_rows, s0_sha = build_staging(manifest_rows)
    per_model = []
    for row in MODEL_ROWS:
        model = row[0]
        print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')}] running {model} ...", flush=True)
        a = run_path_a(row, norm_sha, CLOUD_SHA_EXPECTED)
        b = run_path_b(row, manifest_rows, mean, std, norm_sha, CLOUD_SHA_EXPECTED)
        res = compare_paths(row, a, b)
        per_model.append(res)
        print(f"  pass={res['pass']} z_diff={res['input_z_max_abs_diff']} "
              f"opt_diff={res['input_optical_max_abs_diff']} logits_diff={res['logits_max_abs_diff']:.3e} "
              f"argmax_diff={res['argmax_diff_pixels_total']} cm_equal={res['confusion_equal']} "
              f"forest_f1={res['forest_macro_f1_path_a']:.6f}", flush=True)
    csv_fields = [
        "model", "family", "checkpoint_file", "checkpoint_sha256", "seed", "variant",
        "n_samples", "valid_pixels", "support_ok",
        "input_z_max_abs_diff", "input_z_bitwise_equal", "input_z_sha256_equal",
        "input_optical_max_abs_diff", "input_optical_bitwise_equal", "input_optical_sha256_equal",
        "logits_max_abs_diff", "logits_allclose_atol1e_5_rtol1e_5_numpy",
        "logits_allclose_atol1e_5_rtol1e_5_torch",
        "argmax_diff_pixels_total", "argmax_diff_pixels_valid",
        "pred_raw_diff_pixels_total", "pred_raw_diff_pixels_valid",
        "confidence_max_abs_diff", "confusion_equal",
        "forest_macro_f1_path_a", "forest_macro_f1_path_b", "forest_macro_f1_abs_diff",
        "miou_path_a", "miou_path_b", "miou_abs_diff", "ece_path_a", "pass",
    ]
    with (OUT / "s0_parity_per_model.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in per_model:
            w.writerow({k: r.get(k) for k in csv_fields})
    sanity = sanity_check(per_model)
    summary = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": str(pathlib.Path(__file__).resolve()),
        "scope": "37-point 00109 S0 only; no real/planted cloud inference; no S1-S3; no official full-test scoring",
        "cloud_guard": "cloud_haze_v2.apply_eval_scene/apply_training_cloud/sample_training_cloud_params replaced by raising stubs",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "batch_size": BATCH_SIZE,
        "atol": ATOL,
        "rtol": RTOL,
        "norm_stats_sha256": norm_sha,
        "cloud_haze_v2_sha256": CLOUD_SHA_EXPECTED,
        "staged_manifest": str(STAGED_MANIFEST),
        "staged_manifest_sha256": sha256_file(STAGED_MANIFEST),
        "s0_npz_sha256": {str(k): v for k, v in sorted(s0_sha.items())},
        "s0_old_new_bytes_identical": True,
        "n_models": len(per_model),
        "n_pass": sum(1 for r in per_model if r["pass"]),
        "overall_pass": all(r["pass"] for r in per_model) and sanity["passed"],
        "sanity": sanity,
        "elapsed_seconds": time.time() - t0,
        "models": per_model,
    }
    (OUT / "s0_parity_summary.json").write_text(
        json.dumps(jsonable(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE overall_pass={summary['overall_pass']} n_pass={summary['n_pass']}/{len(per_model)} "
          f"elapsed={summary['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
