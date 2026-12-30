#!/usr/bin/env python3
"""Reconcile B0-1 full 20,148 S0 outputs against Phase 1 Table 2 archive."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
FINAL = BASE.parent
REF_TABLES = FINAL / "phase1_offline_recalc" / "tables"
EXPECTED_PATCHES = 20148
EXPECTED_VALID = 281982992
META_FIELDS = (["patch_id", "shard", "record_idx", "lat", "lon", "utm_epsg", "valid_pixels"]
               + [f"class{c}_counts" for c in range(9)]
               + ["season_valid_djf", "season_valid_mam", "season_valid_jja", "season_valid_son"])
LOCAL_MODELS = ["A13", "A14", "A15", "DualSup13", "DualSup14", "DualSup15",
                "CACstar13", "CACstar14", "CACstar15"]
MAP = {
    "A13": ("A", "20261113", "Clear-Only"),
    "A14": ("A", "20261114", "Clear-Only"),
    "A15": ("A", "20261115", "Clear-Only"),
    "DualSup13": ("DualSup", "20261113", "DualSup"),
    "DualSup14": ("DualSup", "20261114", "DualSup"),
    "DualSup15": ("DualSup", "20261115", "DualSup"),
    "CACstar13": ("CAC", "20261113", "CACstar"),
    "CACstar14": ("CAC", "20261114", "CACstar"),
    "CACstar15": ("CAC", "20261115", "CACstar"),
}
CLASS_NAMES = {1: "natural", 2: "planted", 3: "tree_crops"}


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compute_metrics(cm):
    """cm is 9x9 ints (raw truth 0..8, raw pred 0..8); returns metric dict."""
    classes = {}
    valid_ious = []
    valid_f1s = []
    for c in range(1, 9):
        tp = cm[c][c]
        support = sum(cm[c][p] for p in range(1, 9))
        predicted = sum(cm[t][c] for t in range(1, 9))
        fn = support - tp
        fp = predicted - tp
        p = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else None
        r = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else None
        f1 = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) > 0 else None
        iou = (tp / (tp + fn + fp) * 100.0) if (tp + fn + fp) > 0 else None
        classes[c] = {"support": support, "predicted": predicted, "tp": tp, "fp": fp, "fn": fn,
                      "P_pct": p, "R_pct": r, "F1_pct": f1, "IoU_pct": iou}
        if support > 0:
            valid_f1s.append(f1)
            valid_ious.append(iou)
    forest = [classes[c]["F1_pct"] for c in (1, 2, 3)]
    forest_macro = sum(forest) / 3.0 if all(v is not None for v in forest) else None
    macro_all = sum(valid_f1s) / len(valid_f1s) if valid_f1s else None
    miou = sum(valid_ious) / len(valid_ious) if valid_ious else None
    valid_pixels = sum(classes[c]["support"] for c in range(1, 9))
    return {"classes": classes, "forest_macro_f1_pct": forest_macro,
            "macro_f1_all_valid_pct": macro_all, "miou_pct": miou,
            "valid_pixels": valid_pixels}


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.12f}"
    return v


def diff(a, b):
    if a is None or b is None:
        return None
    return a - b


def main():
    prep = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    received = prep / "received"
    hosts = ["va", "seoul"]
    meta_rows = []
    shard_meta_counts = {}
    shard_valid = {}
    shard_present = {"va": [], "seoul": []}
    errors = []
    for host, start, end in (("va", 0, 511), ("seoul", 512, 1023)):
        for s in range(start, end + 1):
            mp = received / host / "meta" / f"shard_{s:05d}.csv"
            cp = received / host / "s0_conf" / f"shard_{s:05d}.json"
            if not mp.exists() or not cp.exists():
                errors.append(f"missing {host} shard {s:05d} meta={mp.exists()} conf={cp.exists()}")
                continue
            shard_present[host].append(s)
            rows = read_csv(mp)
            conf = json.loads(cp.read_text())
            if len(rows) != conf.get("n_patches"):
                errors.append(f"shard {s} row count {len(rows)} != conf {conf.get('n_patches')}")
            vsum = sum(int(r["valid_pixels"]) for r in rows)
            if vsum != conf.get("valid_pixels"):
                errors.append(f"shard {s} valid sum {vsum} != conf {conf.get('valid_pixels')}")
            for r in rows:
                if int(r["shard"]) != s:
                    errors.append(f"shard col mismatch {r['patch_id']} {r['shard']} vs {s}")
                csum = sum(int(r[f"class{c}_counts"]) for c in range(9))
                if csum != 16384:
                    errors.append(f"class sum {r['patch_id']} = {csum}")
                meta_rows.append(r)
            shard_meta_counts[s] = len(rows)
            shard_valid[s] = vsum
    if errors:
        print("PRE-CHECK ERRORS:", len(errors))
        for e in errors[:20]:
            print(" ", e)
    # duplicate patch ids
    ids = [int(r["patch_id"]) for r in meta_rows]
    dup = len(ids) - len(set(ids))
    total_valid = sum(int(r["valid_pixels"]) for r in meta_rows)
    meta_checks = {
        "n_shards_va": len(shard_present["va"]), "n_shards_seoul": len(shard_present["seoul"]),
        "n_rows": len(meta_rows), "expected_rows": EXPECTED_PATCHES,
        "unique_patch_ids": len(set(ids)), "duplicate_patch_ids": dup,
        "total_valid_pixels": total_valid, "expected_valid_pixels": EXPECTED_VALID,
        "valid_pixels_match": total_valid == EXPECTED_VALID,
        "rows_match": len(meta_rows) == EXPECTED_PATCHES and len(set(ids)) == EXPECTED_PATCHES and dup == 0,
        "all_shards_present": len(shard_present["va"]) == 512 and len(shard_present["seoul"]) == 512,
        "errors": errors[:50], "n_errors": len(errors),
    }
    meta_rows.sort(key=lambda r: int(r["patch_id"]))
    meta_out = prep / "test_20148_metadata.csv"
    tmp = meta_out.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        for r in meta_rows:
            w.writerow({k: r[k] for k in META_FIELDS})
    tmp.replace(meta_out)
    # aggregate confusion
    local_cm = {m: [[0] * 9 for _ in range(9)] for m in LOCAL_MODELS}
    weight_sha = {}
    for host, start, end in (("va", 0, 511), ("seoul", 512, 1023)):
        for s in range(start, end + 1):
            cp = received / host / "s0_conf" / f"shard_{s:05d}.json"
            if not cp.exists():
                continue
            conf = json.loads(cp.read_text())
            for m in LOCAL_MODELS:
                md = conf["models"][m]
                if m not in weight_sha:
                    weight_sha[m] = md.get("sha256")
                cm = md["confusion"]
                if sum(sum(row) for row in cm) != conf.get("valid_pixels"):
                    errors.append(f"shard {s} {m} cm sum != valid")
                for i in range(9):
                    for j in range(9):
                        local_cm[m][i][j] += int(cm[i][j])
    # reference confusion
    ref_conf_path = REF_TABLES / "p03_test20148_confusion_long.csv"
    ref_conf_rows = read_csv(ref_conf_path)
    ref_cm = {(m, seed): [[0] * 9 for _ in range(9)] for m, seed, _ in MAP.values()}
    counts = {}
    for r in ref_conf_rows:
        if r.get("scene") != "S0" or r.get("cloud_seed") != "NA":
            continue
        key = (r["model"], r["train_seed"])
        if key not in ref_cm:
            continue
        t = int(r["truth_id"]); p = int(r["pred_id"]); n = int(r["n"])
        ref_cm[key][t][p] += n
        counts[key] = counts.get(key, 0) + 1
    for key, n in counts.items():
        if n != 64:
            errors.append(f"ref confusion {key} rows {n} != 64")
    # reference class_scores
    ref_sc_path = REF_TABLES / "p03_test20148_class_scores.csv"
    ref_sc = {}
    for r in read_csv(ref_sc_path):
        if r.get("scene") != "S0" or r.get("cloud_seed") != "NA":
            continue
        key = (r["model"], r["train_seed"])
        if key not in ref_cm:
            continue
        if r.get("row_type") != "eval" or r.get("train_seed") == "ALL":
            continue
        ref_sc[(key, int(r["class_id"]))] = r
    # reference p01
    p01_path = REF_TABLES / "p01_test20148_160k_by_seed.csv"
    ref_p01 = {}
    for r in read_csv(p01_path):
        if r.get("model") in LOCAL_MODELS and r.get("split") == "test_20148":
            ref_p01[r["model"]] = r
    tf32 = None
    if (prep / "tf32_vs_fp32_shard00109.json").exists():
        tf32 = json.loads((prep / "tf32_vs_fp32_shard00109.json").read_text())
    out_json = {"generated_utc": utcnow(), "metadata_checks": meta_checks,
                "metadata_csv": str(meta_out), "metadata_csv_sha256": sha256_file(meta_out),
                "precision_full_run": "strict_fp32",
                "precision_settings": {"cudnn_allow_tf32": False, "matmul_allow_tf32": False},
                "tf32_vs_fp32_shard00109_summary": (tf32.get("summary") if tf32 else None),
                "reference_tables": {"confusion": str(ref_conf_path), "class_scores": str(ref_sc_path),
                                     "p01": str(p01_path)},
                "n_errors": len(errors), "errors": errors[:100], "per_model": {}}
    csv_rows = []
    overall = {"cm_max_abs_diff": 0, "cm_abs_sum_diff": 0, "cm_diff_cells": 0,
               "forest_P_R_F1_max_diff_pp": 0.0, "forest_macro_f1_max_diff_pp": 0.0,
               "miou_max_diff_pp": 0.0}
    for lm in LOCAL_MODELS:
        pm, seed, disp = MAP[lm]
        key = (pm, seed)
        lcm = local_cm[lm]
        rcm = ref_cm[key]
        m_local = compute_metrics(lcm)
        m_ref = compute_metrics(rcm)
        diff_mat = [[lcm[i][j] - rcm[i][j] for j in range(9)] for i in range(9)]
        cm_max = max(abs(diff_mat[i][j]) for i in range(9) for j in range(9))
        cm_sum = sum(abs(diff_mat[i][j]) for i in range(9) for j in range(9))
        cm_cells = sum(1 for i in range(9) for j in range(9) if diff_mat[i][j] != 0)
        cm_equal = cm_max == 0
        class_cmp = {}
        max_prf = 0.0
        for c in range(1, 9):
            loc = m_local["classes"][c]
            rf = m_ref["classes"][c]
            sc = ref_sc.get((key, c)) if c <= 3 else None
            entry = {"local": loc, "ref_from_confusion": rf,
                     "local_minus_ref": {k: diff(loc[k], rf[k]) for k in ("P_pct", "R_pct", "F1_pct", "IoU_pct")}}
            if sc is not None:
                entry["ref_class_scores"] = {
                    "support": int(sc["support"]), "predicted": int(sc["predicted"]),
                    "tp": int(sc["tp"]), "fp": int(sc["fp"]), "fn": int(sc["fn"]),
                    "P_pct": float(sc["P_pct"]), "R_pct": float(sc["R_pct"]),
                    "F1_pct": float(sc["F1_pct"]), "macro3_pct": float(sc["macro3_pct"]),
                }
                entry["local_minus_ref_class_scores"] = {
                    "P_pct": diff(loc["P_pct"], float(sc["P_pct"])),
                    "R_pct": diff(loc["R_pct"], float(sc["R_pct"])),
                    "F1_pct": diff(loc["F1_pct"], float(sc["F1_pct"])),
                }
            class_cmp[c] = entry
            if c <= 3:
                for mk in ("P_pct", "R_pct", "F1_pct"):
                    d = abs(loc[mk] - float(sc[mk])) if sc is not None else 0.0
                    max_prf = max(max_prf, d)
        forest_macro_diff = diff(m_local["forest_macro_f1_pct"], m_ref["forest_macro_f1_pct"])
        forest_macro_sc_diff = None
        if ref_sc.get((key, 1)) is not None:
            forest_macro_sc_diff = m_local["forest_macro_f1_pct"] - float(ref_sc[(key, 1)]["macro3_pct"])
        miou_diff = diff(m_local["miou_pct"], m_ref["miou_pct"])
        p01_s0 = float(ref_p01[lm]["S0_pct"]) if lm in ref_p01 else None
        p01_diff = (m_local["forest_macro_f1_pct"] - p01_s0) if p01_s0 is not None else None
        entry = {
            "local_model": lm, "phase1_model": pm, "display_name": disp, "train_seed": seed,
            "weight_sha256_local": weight_sha.get(lm),
            "weight_sha256_p01": ref_p01.get(lm, {}).get("checkpoint_sha256"),
            "n_patches": EXPECTED_PATCHES, "valid_pixels_local": m_local["valid_pixels"],
            "valid_pixels_ref": m_ref["valid_pixels"],
            "valid_pixels_ref_p01": None,
            "local_confusion": lcm, "ref_confusion": rcm, "confusion_diff": diff_mat,
            "confusion_equal": cm_equal, "confusion_max_abs_diff": cm_max,
            "confusion_abs_sum_diff": cm_sum, "confusion_diff_cells": cm_cells,
            "metrics_local": m_local, "metrics_ref_from_confusion": m_ref,
            "class_comparison": class_cmp,
            "forest_macro_f1_pct_local": m_local["forest_macro_f1_pct"],
            "forest_macro_f1_pct_ref": m_ref["forest_macro_f1_pct"],
            "forest_macro_f1_diff_pp": forest_macro_diff,
            "forest_macro_f1_pct_ref_class_scores": (float(ref_sc[(key, 1)]["macro3_pct"]) if ref_sc.get((key, 1)) else None),
            "forest_macro_f1_diff_vs_class_scores_pp": forest_macro_sc_diff,
            "ref_p01_S0_pct": p01_s0,
            "local_minus_p01_S0_pp": p01_diff,
            "miou_pct_local": m_local["miou_pct"], "miou_pct_ref": m_ref["miou_pct"],
            "miou_diff_pp": miou_diff,
            "macro_f1_all_valid_pct_local": m_local["macro_f1_all_valid_pct"],
            "macro_f1_all_valid_pct_ref": m_ref["macro_f1_all_valid_pct"],
            "max_abs_forest_PRF_diff_vs_class_scores_pp": max_prf,
        }
        out_json["per_model"][lm] = entry
        overall["cm_max_abs_diff"] = max(overall["cm_max_abs_diff"], cm_max)
        overall["cm_abs_sum_diff"] = max(overall["cm_abs_sum_diff"], cm_sum)
        overall["cm_diff_cells"] = max(overall["cm_diff_cells"], cm_cells)
        overall["forest_P_R_F1_max_diff_pp"] = max(overall["forest_P_R_F1_max_diff_pp"], max_prf)
        for v in (abs(forest_macro_diff) if forest_macro_diff is not None else 0.0,
                  abs(forest_macro_sc_diff) if forest_macro_sc_diff is not None else 0.0,
                  abs(p01_diff) if p01_diff is not None else 0.0):
            overall["forest_macro_f1_max_diff_pp"] = max(overall["forest_macro_f1_max_diff_pp"], v)
        overall["miou_max_diff_pp"] = max(overall["miou_max_diff_pp"],
                                          abs(miou_diff) if miou_diff is not None else 0.0)
        row = {
            "local_model": lm, "phase1_model": pm, "display_name": disp, "train_seed": seed,
            "weight_sha256": weight_sha.get(lm),
            "valid_pixels_local": m_local["valid_pixels"],
            "valid_pixels_ref": m_ref["valid_pixels"],
            "confusion_equal": cm_equal,
            "confusion_max_abs_diff": cm_max,
            "confusion_abs_sum_diff": cm_sum,
            "confusion_diff_cells": cm_cells,
            "forest_macro_f1_pct_local": fmt(m_local["forest_macro_f1_pct"]),
            "forest_macro_f1_pct_ref": fmt(m_ref["forest_macro_f1_pct"]),
            "forest_macro_f1_ref_class_scores_pct": fmt(entry["forest_macro_f1_pct_ref_class_scores"]),
            "p01_S0_pct_ref": fmt(p01_s0),
            "forest_macro_f1_diff_pp": fmt(forest_macro_diff),
            "forest_macro_f1_diff_vs_class_scores_pp": fmt(forest_macro_sc_diff),
            "local_minus_p01_S0_pp": fmt(p01_diff),
            "miou_pct_local": fmt(m_local["miou_pct"]),
            "miou_pct_ref": fmt(m_ref["miou_pct"]),
            "miou_diff_pp": fmt(miou_diff),
            "macro_f1_all_valid_pct_local": fmt(m_local["macro_f1_all_valid_pct"]),
            "macro_f1_all_valid_pct_ref": fmt(m_ref["macro_f1_all_valid_pct"]),
            "max_abs_forest_PRF_diff_pp": fmt(max_prf),
        }
        for c, cname in CLASS_NAMES.items():
            loc = m_local["classes"][c]
            rf = m_ref["classes"][c]
            for mk in ("P_pct", "R_pct", "F1_pct"):
                row[f"{cname}_{mk}_local"] = fmt(loc[mk])
                row[f"{cname}_{mk}_ref"] = fmt(rf[mk])
                row[f"{cname}_{mk}_diff_pp"] = fmt(diff(loc[mk], rf[mk]))
        csv_rows.append(row)
    out_json["overall_max_errors"] = overall
    out_json["all_confusion_equal"] = all(out_json["per_model"][m]["confusion_equal"] for m in LOCAL_MODELS)
    out_json["all_valid_pixels_match"] = all(
        out_json["per_model"][m]["valid_pixels_local"] == EXPECTED_VALID == out_json["per_model"][m]["valid_pixels_ref"]
        for m in LOCAL_MODELS)
    out_json["errors"] = errors[:100]
    out_json["n_errors"] = len(errors)
    json_out = prep / "s0_full_20148_reconciliation.json"
    tmpj = json_out.with_suffix(".json.tmp")
    tmpj.write_text(json.dumps(out_json, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmpj.replace(json_out)
    csv_out = prep / "s0_full_20148_reconciliation.csv"
    with open(csv_out, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(json.dumps({"metadata_checks": meta_checks, "overall_max_errors": overall,
                      "all_confusion_equal": out_json["all_confusion_equal"],
                      "all_valid_pixels_match": out_json["all_valid_pixels_match"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
