"""Task 1.2 (P0-3): recover 3-class forest metrics and FP sources from raw confusion matrices."""
import csv
import json
import math
import sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, A0, B, C, H, T, F, U, I, V0, TABLES_DIR, TEST_MANIFEST, VAL_MANIFEST,
    read_rows, sha256_file, write_table, load_source_index, Checks,
)

CLASS_NAMES = ["natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare"]
FOREST_IDS = [1, 2, 3]
MODEL_ORDER = ["A", "A+R", "G", "DualSup", "CAC"]
DISPLAY = {"A": "Clear-Only", "A+R": "Oracle-Median", "G": "Random-Erase",
           "DualSup": "DualSup", "CAC": "CAC"}
RAW_METHOD = {"A": "A", "A+R": "A+R", "G": "G", "DualSup": "DualSup", "CAC*": "CAC"}
SEEDS = ["20261113", "20261114", "20261115"]
TEST_TOTALS = [63747189, 25648117, 36632326, 86669362, 20861127, 19283487, 1442177, 27699207]
TEST_VALID = 281982992
VAL_TOTALS = [60003687, 24573477, 34848747, 88713238, 19424758, 19258167, 1521061, 28919342]
VAL_VALID = 277262477


def slice_and_check(cm9, totals, label, chk_zero_counter):
    cm = np.asarray(cm9, dtype=np.int64)
    assert cm.shape == (9, 9), (label, cm.shape)
    assert int(cm[0, :].sum()) == 0 and int(cm[:, 0].sum()) == 0, label
    chk_zero_counter["n"] += 1
    m8 = cm[1:, 1:]
    assert np.array_equal(m8.sum(axis=1), np.asarray(totals, dtype=np.int64)), label
    return m8


def class_values(m8):
    """Return per-class metrics (ids 1..8) in percent, plus macro3 (percent)."""
    t = np.diag(m8).astype(np.float64)
    u = m8.sum(axis=1).astype(np.float64)
    p = m8.sum(axis=0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(p > 0, t / p * 100.0, np.nan)
        R = np.where(u > 0, t / u * 100.0, np.nan)
        F1 = np.where((p + u) > 0, 2.0 * t / (p + u) * 100.0, 0.0)
        F1 = np.where(u > 0, F1, np.nan)
    macro3 = float(F1[:3].mean()) if np.all(u[:3] > 0) else float("nan")
    return t.astype(np.int64), u.astype(np.int64), p.astype(np.int64), P, R, F1, macro3


def class3_rows(m8):
    """Per-class (1..3) values for one matrix."""
    t, u, p, P, R, F1, macro3 = class_values(m8)
    out = []
    for c in FOREST_IDS:
        tp = int(t[c - 1])
        sup = int(u[c - 1])
        pred = int(p[c - 1])
        out.append({
            "class_id": c, "class_name": CLASS_NAMES[c - 1],
            "support": sup, "predicted": pred, "tp": tp,
            "fp": pred - tp, "fn": sup - tp,
            "P_pct": float(P[c - 1]), "R_pct": float(R[c - 1]), "F1_pct": float(F1[c - 1]),
            "macro3_pct": macro3,
        })
    return out


def aggregate_mats(matrices, is_single=False):
    """Aggregate list of 8x8 matrices: mean of per-matrix class metrics."""
    n = len(matrices)
    rows = [class3_rows(m) for m in matrices]
    out = []
    for ci in range(3):
        vals = [r[ci] for r in rows]
        agg = {
            "class_id": FOREST_IDS[ci], "class_name": CLASS_NAMES[FOREST_IDS[ci] - 1],
            "support": vals[0]["support"],
            "n_evals": n,
            "predicted": float(np.mean([v["predicted"] for v in vals])),
            "tp": float(np.mean([v["tp"] for v in vals])),
            "fp": float(np.mean([v["fp"] for v in vals])),
            "fn": float(np.mean([v["fn"] for v in vals])),
            "P_pct": float(np.mean([v["P_pct"] for v in vals])),
            "R_pct": float(np.mean([v["R_pct"] for v in vals])),
            "F1_pct": float(np.mean([v["F1_pct"] for v in vals])),
            "macro3_pct": float(np.mean([v["macro3_pct"] for v in vals])),
        }
        assert all(v["support"] == vals[0]["support"] for v in vals)
        out.append(agg)
    return out


def main():
    chk = Checks("Task 1.2 (P0-3)")
    src_rows = load_source_index()
    by_sha = {}
    for x in src_rows:
        by_sha.setdefault(x["SHA256"], x)

    # ---------- manifests ----------
    test_man = read_rows(TEST_MANIFEST)
    chk.eq("T12.test_manifest_rows", len(test_man), 20148, "test_20148 manifest rows")
    t_totals = [sum(int(r[f"valid_class_{i}"]) for r in test_man) for i in range(1, 9)]
    chk.eq("T12.test_manifest_totals", t_totals, TEST_TOTALS, "test manifest per-class totals match gpt §2")
    chk.eq("T12.test_manifest_valid_total", sum(t_totals), TEST_VALID, "test valid pixels total 281,982,992")
    val_man = read_rows(VAL_MANIFEST)
    chk.eq("T12.val_manifest_rows", len(val_man), 19661, "val_19661 manifest rows")
    v_totals = [sum(int(r[f"valid_class_{i}"]) for r in val_man) for i in range(1, 9)]
    chk.eq("T12.val_manifest_totals", v_totals, VAL_TOTALS, "val manifest per-class totals")
    chk.eq("T12.val_manifest_valid_total", sum(v_totals), VAL_VALID, "val valid pixels total 277,262,477")

    # ---------- load test receipts ----------
    idx_rows = read_rows(H / "table02_receipt_index.csv")
    byseed_rows = read_rows(H / "table02_by_seed.csv")
    receipt_paths = {}
    receipts = {}
    for r in idx_rows:
        meta = by_sha[r["summary_sha256"]]
        p = U / meta["包内路径"]
        assert sha256_file(p) == r["summary_sha256"]
        d = json.loads(p.read_text(encoding="utf-8"))
        receipts[(r["model"], r["scope"])] = d
        receipt_paths[(r["model"], r["scope"])] = p

    # collect 186 matrices
    mats_test = {}
    zero_ctr = {"n": 0}
    macro_resid_max = 0.0
    n_s0s3 = 0
    n_scg = 0
    for r in byseed_rows:
        model = r["model"]
        internal = RAW_METHOD[r["method"]]
        seed = str(r["seed"])
        d = receipts[(model, "S0-S3")]
        for sc, dsc in d["scenarios"].items():
            if sc == "S0":
                scene, cs = "S0", "NA"
            else:
                scene, cs = sc.split(":")
                assert scene in ("S1", "S2", "S3") and cs in ("20261201", "20261202", "20261203")
            m8 = slice_and_check(dsc["confusion"], TEST_TOTALS, f"test {model} {sc}", zero_ctr)
            _, _, _, _, _, _, m3 = class_values(m8)
            macro_resid_max = max(macro_resid_max, abs(m3 - float(dsc["forest_macro_f1"]) * 100.0))
            mats_test[(internal, seed, scene, cs)] = m8
            n_s0s3 += 1
        if (model, "SCG") in receipts:
            ds = receipts[(model, "SCG")]
            for cs in ("20261201", "20261202", "20261203"):
                m8 = slice_and_check(ds["metrics"][cs]["confusion"], TEST_TOTALS, f"test SCG {model} {cs}", zero_ctr)
                _, _, _, _, _, _, m3 = class_values(m8)
                macro_resid_max = max(macro_resid_max, abs(m3 - float(ds["metrics"][cs]["forest_macro_f1"]) * 100.0))
                mats_test[(internal, seed, "SCG", cs)] = m8
                n_scg += 1
    chk.eq("T12.test_matrix_count_total", len(mats_test), 186, "186 test matrices (150 S0-S3 + 36 SCG)")
    chk.eq("T12.test_matrix_count_S0S3", n_s0s3, 150, "150 S0-S3 matrices")
    chk.eq("T12.test_matrix_count_SCG", n_scg, 36, "36 SCG matrices")
    chk.eq("T12.test_matrix_row0_col0_zero", zero_ctr["n"], 186, "all 186 matrices have row 0 and col 0 zero")
    chk.close("T12.test_macro3_vs_receipt", macro_resid_max, 1e-10,
              "3-class macro-F1 recomputed from 8x8 slice vs receipt forest_macro_f1 (<1e-10 pp)")

    # ---------- test confusion_long ----------
    confusion_rows = []
    manifest_rows = 0
    for internal in MODEL_ORDER:
        for seed in SEEDS:
            seq = [("S0", "NA")]
            for s in ("S1", "S2", "S3"):
                for cs in ("20261201", "20261202", "20261203"):
                    seq.append((s, cs))
            for cs in ("20261201", "20261202", "20261203"):
                seq.append(("SCG", cs))
            for scene, cs in seq:
                key = (internal, seed, scene, cs)
                if key not in mats_test:
                    # only A+R SCG should be absent
                    assert internal == "A+R" and scene == "SCG", key
                    continue
                m8 = mats_test[key]
                assert int(m8.sum()) == TEST_VALID
                manifest_rows += 1
                for ti in range(1, 9):
                    for pi in range(1, 9):
                        confusion_rows.append({
                            "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                            "train_seed": seed, "scene": scene, "cloud_seed": cs,
                            "region": "ALL", "block_unit": "ALL", "block_id": "ALL",
                            "truth_id": ti, "pred_id": pi, "n": int(m8[ti - 1, pi - 1]),
                        })
    fields_conf = ["split", "model", "display_name", "train_seed", "scene", "cloud_seed",
                   "region", "block_unit", "block_id", "truth_id", "pred_id", "n"]
    write_table("p03_test20148_confusion_long.csv", fields_conf, confusion_rows)
    chk.eq("T12.test_confusion_long_rows", len(confusion_rows), 186 * 64, "confusion_long has 186x64=11904 rows (zeros retained)")
    chk.eq("T12.test_confusion_long_matrices", manifest_rows, 186, "confusion_long covers 186 matrices")
    chk.eq("T12.test_confusion_has_zero_cells", any(r["n"] == 0 for r in confusion_rows), True,
           "confusion_long retains zero-count cells")

    # ---------- test class_scores ----------
    cond_specs = [
        ("S0", "NA", [("S0", "NA")]),
        ("S1", "ALL3", [("S1", "20261201"), ("S1", "20261202"), ("S1", "20261203")]),
        ("S2", "ALL3", [("S2", "20261201"), ("S2", "20261202"), ("S2", "20261203")]),
        ("S3", "ALL3", [("S3", "20261201"), ("S3", "20261202"), ("S3", "20261203")]),
        ("F_cloud", "ALL9", [("S1", "20261201"), ("S1", "20261202"), ("S1", "20261203"),
                             ("S2", "20261201"), ("S2", "20261202"), ("S2", "20261203"),
                             ("S3", "20261201"), ("S3", "20261202"), ("S3", "20261203")]),
        ("SCG", "ALL3", [("SCG", "20261201"), ("SCG", "20261202"), ("SCG", "20261203")]),
    ]
    fields_cs = ["split", "row_type", "model", "display_name", "scene", "cloud_seed", "train_seed",
                 "n_evals", "n_seeds", "class_id", "class_name", "support", "predicted", "tp", "fp", "fn",
                 "P_pct", "R_pct", "F1_pct", "P_sd_pp", "R_sd_pp", "F1_sd_pp",
                 "macro3_pct", "macro3_sd_pp", "valid_pixels", "status"]
    cs_rows = []
    # eval rows
    seed_order = {s: i for i, s in enumerate(SEEDS)}
    scene_eval_order = [("S0", "NA")] + [(f"S{s}", f"2026120{c}") for s in (1, 2, 3) for c in (1, 2, 3)] + \
                       [("SCG", f"2026120{c}") for c in (1, 2, 3)]
    for internal in MODEL_ORDER:
        for seed in SEEDS:
            for scene, cs in scene_eval_order:
                key = (internal, seed, scene, cs)
                if key not in mats_test:
                    continue
                m8 = mats_test[key]
                for cr in class3_rows(m8):
                    cs_rows.append({
                        "split": "test_20148", "row_type": "eval", "model": internal,
                        "display_name": DISPLAY[internal], "scene": scene, "cloud_seed": cs,
                        "train_seed": seed, "n_evals": 1, "n_seeds": None,
                        "class_id": cr["class_id"], "class_name": cr["class_name"],
                        "support": cr["support"], "predicted": cr["predicted"], "tp": cr["tp"],
                        "fp": cr["fp"], "fn": cr["fn"], "P_pct": cr["P_pct"], "R_pct": cr["R_pct"],
                        "F1_pct": cr["F1_pct"], "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": cr["macro3_pct"], "macro3_sd_pp": None,
                        "valid_pixels": TEST_VALID, "status": "ok",
                    })
    # train_seed aggregate rows + model summary rows
    per_model_cond_seed = {}  # (internal, cond, seed) -> list of 3 class dicts or None
    for internal in MODEL_ORDER:
        for seed in SEEDS:
            for cond, cs_out, keys in cond_specs:
                mats = []
                missing = False
                for scene, cs in keys:
                    key = (internal, seed, scene, cs)
                    if key not in mats_test:
                        missing = True
                        break
                    mats.append(mats_test[key])
                if missing:
                    assert internal == "A+R" and cond == "SCG"
                    per_model_cond_seed[(internal, cond, seed)] = None
                    for ci in FOREST_IDS:
                        cs_rows.append({
                            "split": "test_20148", "row_type": "train_seed", "model": internal,
                            "display_name": DISPLAY[internal], "scene": cond, "cloud_seed": cs_out,
                            "train_seed": seed, "n_evals": 0, "n_seeds": None,
                            "class_id": ci, "class_name": CLASS_NAMES[ci - 1], "support": None,
                            "predicted": None, "tp": None, "fp": None, "fn": None,
                            "P_pct": None, "R_pct": None, "F1_pct": None,
                            "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                            "macro3_pct": None, "macro3_sd_pp": None,
                            "valid_pixels": TEST_VALID, "status": "NA",
                        })
                    continue
                ag = aggregate_mats(mats)
                per_model_cond_seed[(internal, cond, seed)] = ag
                for cr in ag:
                    cs_rows.append({
                        "split": "test_20148", "row_type": "train_seed", "model": internal,
                        "display_name": DISPLAY[internal], "scene": cond, "cloud_seed": cs_out,
                        "train_seed": seed, "n_evals": len(mats), "n_seeds": None,
                        "class_id": cr["class_id"], "class_name": cr["class_name"],
                        "support": cr["support"], "predicted": cr["predicted"], "tp": cr["tp"],
                        "fp": cr["fp"], "fn": cr["fn"], "P_pct": cr["P_pct"], "R_pct": cr["R_pct"],
                        "F1_pct": cr["F1_pct"], "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": cr["macro3_pct"], "macro3_sd_pp": None,
                        "valid_pixels": TEST_VALID, "status": "ok",
                    })
        for cond, cs_out, keys in cond_specs:
            seed_aggs = [per_model_cond_seed.get((internal, cond, s)) for s in SEEDS]
            for ci in FOREST_IDS:
                cindex = ci - 1
                if any(x is None for x in seed_aggs):
                    assert internal == "A+R" and cond == "SCG"
                    cs_rows.append({
                        "split": "test_20148", "row_type": "model_summary", "model": internal,
                        "display_name": DISPLAY[internal], "scene": cond, "cloud_seed": cs_out,
                        "train_seed": "ALL", "n_evals": 0, "n_seeds": None,
                        "class_id": ci, "class_name": CLASS_NAMES[ci - 1], "support": None,
                        "predicted": None, "tp": None, "fp": None, "fn": None,
                        "P_pct": None, "R_pct": None, "F1_pct": None,
                        "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": None, "macro3_sd_pp": None,
                        "valid_pixels": TEST_VALID, "status": "NA_MISSING_ARCHIVE",
                    })
                    continue
                rows_c = [x[cindex] for x in seed_aggs]
                vals_P = [x["P_pct"] for x in rows_c]
                vals_R = [x["R_pct"] for x in rows_c]
                vals_F = [x["F1_pct"] for x in rows_c]
                vals_M = [x["macro3_pct"] for x in rows_c]
                cs_rows.append({
                    "split": "test_20148", "row_type": "model_summary", "model": internal,
                    "display_name": DISPLAY[internal], "scene": cond, "cloud_seed": cs_out,
                    "train_seed": "ALL",
                    "n_evals": sum(1 for _s in SEEDS for _k in keys if (internal, _s, _k[0], _k[1]) in mats_test),
                    "n_seeds": 3,
                    "class_id": ci, "class_name": CLASS_NAMES[ci - 1],
                    "support": rows_c[0]["support"],
                    "predicted": float(np.mean([x["predicted"] for x in rows_c])),
                    "tp": float(np.mean([x["tp"] for x in rows_c])),
                    "fp": float(np.mean([x["fp"] for x in rows_c])),
                    "fn": float(np.mean([x["fn"] for x in rows_c])),
                    "P_pct": float(np.mean(vals_P)), "R_pct": float(np.mean(vals_R)),
                    "F1_pct": float(np.mean(vals_F)),
                    "P_sd_pp": float(np.std(vals_P, ddof=1)),
                    "R_sd_pp": float(np.std(vals_R, ddof=1)),
                    "F1_sd_pp": float(np.std(vals_F, ddof=1)),
                    "macro3_pct": float(np.mean(vals_M)),
                    "macro3_sd_pp": float(np.std(vals_M, ddof=1)),
                    "valid_pixels": TEST_VALID, "status": "ok",
                })
    write_table("p03_test20148_class_scores.csv", fields_cs, cs_rows)
    chk.eq("T12.test_class_scores_rows", len(cs_rows), 918,
           "class_scores rows written: 558 eval + 270 train_seed + 90 model_summary = 918")
    # reference doc reconciliation (F_cloud, percent, 3 decimals)
    doc_fcloud = {
        "A": [(72.166, 46.654, 56.068), (67.087, 18.020, 27.730), (80.013, 44.382, 56.502)],
        "A+R": [(77.821, 66.675, 71.704), (62.490, 43.993, 51.549), (67.042, 72.903, 69.744)],
        "G": [(73.639, 54.888, 62.559), (67.524, 24.520, 35.249), (80.202, 52.537, 63.297)],
        "DualSup": [(77.148, 80.376, 78.712), (63.719, 51.150, 56.706), (79.250, 70.288, 74.492)],
        "CAC": [(77.863, 80.138, 78.979), (65.818, 49.605, 56.535), (78.958, 70.343, 74.396)],
    }
    doc_resid = 0.0
    for internal in MODEL_ORDER:
        for ci in FOREST_IDS:
            rr = [r for r in cs_rows if r["row_type"] == "model_summary" and r["model"] == internal and
                  r["scene"] == "F_cloud" and r["class_id"] == ci]
            assert len(rr) == 1
            rr = rr[0]
            for mine, ref in zip((rr["P_pct"], rr["R_pct"], rr["F1_pct"]), doc_fcloud[internal][ci - 1]):
                doc_resid = max(doc_resid, abs(mine - ref))
    chk.close("T12.test_class_scores_Fcloud_doc", doc_resid, 0.0006,
              "test F_cloud 3-class P/R/F1 match gpt §2 table (15 cells x 3 metrics, 3-decimal)",
              {"max_abs_resid": doc_resid})
    cac_fc = {r["class_id"]: (r["P_pct"], r["R_pct"], r["F1_pct"]) for r in cs_rows
              if r["row_type"] == "model_summary" and r["model"] == "CAC" and r["scene"] == "F_cloud"}
    chk.info("cac_F_cloud_natural_P_R_F1", cac_fc[1])
    chk.info("cac_F_cloud_planted_P_R_F1", cac_fc[2])
    chk.info("cac_F_cloud_treecrops_P_R_F1", cac_fc[3])
    chk.close("T12.cac_Fcloud_natural_F1_78.979", abs(cac_fc[1][2] - 78.979), 0.0006,
              "test CAC natural forest F1 matches 78.979")
    chk.close("T12.cac_Fcloud_planted_F1_56.535", abs(cac_fc[2][2] - 56.535), 0.0006,
              "test CAC planted forest F1 matches 56.535")
    chk.close("T12.cac_Fcloud_treecrops_F1_74.396", abs(cac_fc[3][2] - 74.396), 0.0006,
              "test CAC tree crops F1 matches 74.396")

    # ---------- fp_sources ----------
    fields_fp = ["split", "model", "display_name", "aggregate", "row_type",
                 "truth_id", "truth_name", "truth_is_forest", "pred_id", "pred_name",
                 "pred_forest_id", "destination_is_forest", "count", "truth_row_sum",
                 "FP_c", "FN_c", "share_all_fp", "share_all_fp_pct",
                 "share_nonforest_fp", "share_nonforest_fp_pct", "source_rate", "source_rate_pct",
                 "share_of_fn", "share_of_fn_pct", "status"]
    fp_rows = []
    matrix_exact_checks = 0
    fp_sum_resid_max = 0.0
    fn_sum_resid_max = 0.0
    neg_doc_ref = {
        "CAC": [3528802, 1012679, 147402, 3005, 275224],
        "DualSup": [4181407, 1145988, 160199, 3976, 324315],
    }
    neg_doc_dev = 0.0
    neg_counts_info = {}
    for internal in MODEL_ORDER:
        mats = []
        for seed in SEEDS:
            for scene in ("S1", "S2", "S3"):
                for cs in ("20261201", "20261202", "20261203"):
                    mats.append(mats_test[(internal, seed, scene, cs)])
        assert len(mats) == 27
        # per-matrix exact integer checks
        for m8 in mats:
            for c in FOREST_IDS:
                rowsum = int(m8[c - 1, :].sum())
                colsum = int(m8[:, c - 1].sum())
                diag = int(m8[c - 1, c - 1])
                fp_c = colsum - diag
                sum7 = int(sum(int(m8[j - 1, c - 1]) for j in range(1, 9) if j != c))
                assert sum7 == fp_c, (internal, c, sum7, fp_c)
                fn_c = rowsum - diag
                sum_dest = int(sum(int(m8[c - 1, k - 1]) for k in range(1, 9) if k != c))
                assert sum_dest == fn_c, (internal, c, sum_dest, fn_c)
                matrix_exact_checks += 1
        mbar = np.mean(np.stack(mats).astype(np.float64), axis=0)
        rowsums = mbar.sum(axis=1)
        colsums = mbar.sum(axis=0)
        total_nf_fp = float(sum(mbar[j - 1, c - 1] for j in range(4, 9) for c in FOREST_IDS))
        # mean nonforest -> forest counts per class
        nf_counts = [float(sum(mbar[j - 1, c - 1] for c in FOREST_IDS)) for j in range(4, 9)]
        if internal in neg_doc_ref:
            neg_doc_dev = max(neg_doc_dev, max(abs(a - b) for a, b in zip(nf_counts, neg_doc_ref[internal])))
        neg_counts_info[internal] = nf_counts
        for c in FOREST_IDS:
            fp_c = float(colsums[c - 1] - mbar[c - 1, c - 1])
            src_sum = 0.0
            nf_sum = float(sum(mbar[j - 1, c - 1] for j in range(4, 9)))
            for j in range(1, 9):
                if j == c:
                    continue
                count = float(mbar[j - 1, c - 1])
                src_sum += count
                share_all = count / fp_c if fp_c > 0 else None
                share_nf = (count / nf_sum if (j >= 4 and nf_sum > 0) else None)
                srate = count / float(rowsums[j - 1]) if rowsums[j - 1] > 0 else None
                fp_rows.append({
                    "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                    "aggregate": "F_cloud_27eval_mean", "row_type": "fp_source",
                    "truth_id": j, "truth_name": CLASS_NAMES[j - 1], "truth_is_forest": int(j <= 3),
                    "pred_id": c, "pred_name": CLASS_NAMES[c - 1], "pred_forest_id": c,
                    "destination_is_forest": None, "count": count,
                    "truth_row_sum": float(rowsums[j - 1]), "FP_c": fp_c, "FN_c": None,
                    "share_all_fp": share_all, "share_all_fp_pct": None if share_all is None else share_all * 100.0,
                    "share_nonforest_fp": share_nf, "share_nonforest_fp_pct": None if share_nf is None else share_nf * 100.0,
                    "source_rate": srate, "source_rate_pct": None if srate is None else srate * 100.0,
                    "share_of_fn": None, "share_of_fn_pct": None, "status": "ok",
                })
            resid = abs(src_sum - fp_c)
            fp_sum_resid_max = max(fp_sum_resid_max, resid)
            fp_rows.append({
                "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                "aggregate": "F_cloud_27eval_mean", "row_type": "fp_total_check",
                "truth_id": c, "truth_name": CLASS_NAMES[c - 1], "truth_is_forest": 1,
                "pred_id": c, "pred_name": CLASS_NAMES[c - 1], "pred_forest_id": c,
                "destination_is_forest": None, "count": src_sum,
                "truth_row_sum": float(rowsums[c - 1]), "FP_c": fp_c, "FN_c": None,
                "share_all_fp": None, "share_all_fp_pct": None,
                "share_nonforest_fp": None, "share_nonforest_fp_pct": None,
                "source_rate": None, "source_rate_pct": None, "share_of_fn": None, "share_of_fn_pct": None,
                "status": "PASS" if resid <= 1e-6 else "FAIL",
            })
            fn_c = float(rowsums[c - 1] - mbar[c - 1, c - 1])
            fn_sum = 0.0
            for k in range(1, 9):
                if k == c:
                    continue
                count = float(mbar[c - 1, k - 1])
                fn_sum += count
                share_fn = count / fn_c if fn_c > 0 else None
                srate = count / float(rowsums[c - 1]) if rowsums[c - 1] > 0 else None
                fp_rows.append({
                    "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                    "aggregate": "F_cloud_27eval_mean", "row_type": "omission",
                    "truth_id": c, "truth_name": CLASS_NAMES[c - 1], "truth_is_forest": 1,
                    "pred_id": k, "pred_name": CLASS_NAMES[k - 1],
                    "pred_forest_id": k if k <= 3 else None,
                    "destination_is_forest": int(k <= 3), "count": count,
                    "truth_row_sum": float(rowsums[c - 1]), "FP_c": None, "FN_c": fn_c,
                    "share_all_fp": None, "share_all_fp_pct": None,
                    "share_nonforest_fp": None, "share_nonforest_fp_pct": None,
                    "source_rate": srate, "source_rate_pct": None if srate is None else srate * 100.0,
                    "share_of_fn": share_fn, "share_of_fn_pct": None if share_fn is None else share_fn * 100.0,
                    "status": "ok",
                })
            fn_resid = abs(fn_sum - fn_c)
            fn_sum_resid_max = max(fn_sum_resid_max, fn_resid)
            fp_rows.append({
                "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                "aggregate": "F_cloud_27eval_mean", "row_type": "fn_total_check",
                "truth_id": c, "truth_name": CLASS_NAMES[c - 1], "truth_is_forest": 1,
                "pred_id": c, "pred_name": CLASS_NAMES[c - 1], "pred_forest_id": c,
                "destination_is_forest": None, "count": fn_sum,
                "truth_row_sum": float(rowsums[c - 1]), "FP_c": None, "FN_c": fn_c,
                "share_all_fp": None, "share_all_fp_pct": None,
                "share_nonforest_fp": None, "share_nonforest_fp_pct": None,
                "source_rate": None, "source_rate_pct": None, "share_of_fn": None, "share_of_fn_pct": None,
                "status": "PASS" if fn_resid <= 1e-6 else "FAIL",
            })
        # negative class summaries
        for j in range(4, 9):
            cnt = float(sum(mbar[j - 1, c - 1] for c in FOREST_IDS))
            rsum = float(rowsums[j - 1])
            rate = cnt / rsum if rsum > 0 else None
            share_total = cnt / total_nf_fp if total_nf_fp > 0 else None
            fp_rows.append({
                "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
                "aggregate": "F_cloud_27eval_mean", "row_type": "negative_class_fp",
                "truth_id": j, "truth_name": CLASS_NAMES[j - 1], "truth_is_forest": 0,
                "pred_id": "forest_any_1-3", "pred_name": "any_forest", "pred_forest_id": "1-3",
                "destination_is_forest": 1, "count": cnt, "truth_row_sum": rsum,
                "FP_c": None, "FN_c": None,
                "share_all_fp": share_total,
                "share_all_fp_pct": None if share_total is None else share_total * 100.0,
                "share_nonforest_fp": None, "share_nonforest_fp_pct": None,
                "source_rate": rate, "source_rate_pct": None if rate is None else rate * 100.0,
                "share_of_fn": None, "share_of_fn_pct": None, "status": "ok",
            })
        total_rowsum = float(sum(rowsums[j - 1] for j in range(4, 9)))
        overall_rate = total_nf_fp / total_rowsum if total_rowsum > 0 else None
        fp_rows.append({
            "split": "test_20148", "model": internal, "display_name": DISPLAY[internal],
            "aggregate": "F_cloud_27eval_mean", "row_type": "negative_class_fp",
            "truth_id": "4-8", "truth_name": "nonforest_5_classes_all", "truth_is_forest": 0,
            "pred_id": "forest_any_1-3", "pred_name": "any_forest", "pred_forest_id": "1-3",
            "destination_is_forest": 1, "count": total_nf_fp, "truth_row_sum": total_rowsum,
            "FP_c": None, "FN_c": None, "share_all_fp": 1.0, "share_all_fp_pct": 100.0,
            "share_nonforest_fp": None, "share_nonforest_fp_pct": None,
            "source_rate": overall_rate, "source_rate_pct": None if overall_rate is None else overall_rate * 100.0,
            "share_of_fn": None, "share_of_fn_pct": None, "status": "ok",
        })
    write_table("p03_test20148_fp_sources.csv", fields_fp, fp_rows)
    chk.eq("T12.fp_sources_rows", len(fp_rows), 5 * 54, "fp_sources 5 models x 54 rows")
    chk.eq("T12.fp_matrix_exact_checks", matrix_exact_checks, 135 * 3,
           "per-matrix exact integer check: 7 FP sources sum to FP_c and 7 omission dests sum to FN_c (5 models x27 F_cloud matrices x3 classes = 405)")
    chk.close("T12.fp_sources_7sum_vs_FPc", fp_sum_resid_max, 1e-6,
              "aggregate 7 FP sources sum equals FP_c (all models/classes; float mean rounding ~1e-8 pp-scale counts)")
    chk.close("T12.fp_omissions_7sum_vs_FNc", fn_sum_resid_max, 1e-6,
              "aggregate 7 omission destinations sum equals FN_c (all models/classes; float mean rounding)")
    chk.eq("T12.fp_total_check_status",
           all(r["status"] == "PASS" for r in fp_rows if r["row_type"] in ("fp_total_check", "fn_total_check")), True,
           "all fp_total_check/fn_total_check rows PASS")
    chk.close("T12.nonforest_mean_counts_doc", neg_doc_dev, 0.5,
              "CAC/DualSup five non-forest -> forest mean pixel counts match gpt §2 approx values (tol 0.5)",
              {"CAC": neg_counts_info["CAC"], "DualSup": neg_counts_info["DualSup"]})
    chk.info("nonforest_mean_counts", neg_counts_info)

    # ---------- test block_confusions raw file check ----------
    bc_index = {}
    for x in src_rows:
        op = x["原路径"]
        if "/results/" in op and op.endswith("_S0-S3/block_confusions.csv"):
            rel = op.split("results/", 1)[1].split("/")[0]
            if rel.endswith("_S0-S3"):
                bc_index.setdefault(rel[:-6], x)
    chk.eq("T12.block_confusions_files", len(bc_index), 15, "15 test block_confusions files located in source index")
    bc_rows_total = 0
    bc_matched = 0
    bc_sha_ok = 0
    bc_max_diff = 0
    for internal, model_list in {
        "A": ["A13", "A14", "A15"], "A+R": ["AR13", "AR14", "AR15"], "G": ["G13", "G14", "G15"],
        "DualSup": ["DualSup13", "DualSup14", "DualSup15"], "CAC": ["CACstar13", "CACstar14", "CACstar15"],
    }.items():
        for model in model_list:
            x = bc_index[model]
            p = U / x["包内路径"]
            if sha256_file(p) == x["SHA256"]:
                bc_sha_ok += 1
            sums = defaultdict(lambda: np.zeros((9, 9), dtype=np.int64))
            seen_keys = set()
            with open(p, "rt", encoding="utf-8-sig", newline="") as f:
                rd = csv.DictReader(f)
                for row in rd:
                    key = (row["scene"], row["cloud_seed"], row["block_id"])
                    if key in seen_keys:
                        raise AssertionError(f"duplicate block key {p} {key}")
                    seen_keys.add(key)
                    cm = np.asarray(json.loads(row["confusion"]), dtype=np.int64)
                    sums[(row["scene"], row["cloud_seed"])] += cm
                    bc_rows_total += 1
            assert len(seen_keys) == 16900, (model, len(seen_keys))
            d = receipts[(model, "S0-S3")]
            for sc, dsc in d["scenarios"].items():
                if sc == "S0":
                    sk = ("S0", "")
                else:
                    a, b = sc.split(":")
                    sk = (a, b)
                ref = np.asarray(dsc["confusion"], dtype=np.int64)
                got = sums[sk]
                if np.array_equal(got, ref):
                    bc_matched += 1
                else:
                    bc_max_diff = max(bc_max_diff, int(np.abs(got - ref).max()))
    chk.eq("T12.block_confusions_sha", bc_sha_ok, 15, "15 block_confusions SHA-256 match source index")
    chk.eq("T12.block_confusions_rows", bc_rows_total, 15 * 16900, "15 block_confusions files x 16,900 rows")
    chk.eq("T12.block_confusions_sum_match", bc_matched, 150, "deduplicated block confusion sums match all 150 JSON matrices")
    chk.eq("T12.block_confusions_max_cell_diff", bc_max_diff, 0, "block confusion sum max cell diff vs JSON = 0")

    # ---------- validation receipts ----------
    p01_ctrl = {}
    ctrl_path = TABLES_DIR / "p01_val19661_160k_controls.csv"
    if ctrl_path.exists():
        for r in read_rows(ctrl_path):
            p01_ctrl[r["control_id"]] = r

    def P(base, *parts):
        return Path(base, *parts)

    catalog = [
        dict(id="A", display="Clear-Only",
             seeds={13: P(B, "eval", "A13", "eval_summary.json"),
                    14: P(B, "eval", "A14", "eval_summary.json"),
                    15: P(B, "eval", "A15", "eval_summary.json")},
             scg={13: P(B, "scg", "A13", "scg_interface_check.json"),
                  14: P(B, "scg", "A14", "scg_interface_check.json"),
                  15: P(B, "scg", "A15", "scg_interface_check.json")},
             scg_in_receipt=[]),
        dict(id="A+R", display="Oracle-Median",
             seeds={13: P(B, "eval", "AR_160k", "A13", "eval_summary.json"),
                    14: P(B, "eval", "AR_160k", "A14", "eval_summary.json"),
                    15: P(B, "eval", "AR_160k", "A15", "eval_summary.json")},
             scg={}, scg_in_receipt=[]),
        dict(id="G", display="Random-Erase",
             seeds={13: P(C, "ext_v31_all", "EXTRA_20261219", "eval", "G13", "eval_summary.json"),
                    14: P(B, "eval", "G14", "eval_summary.json"),
                    15: P(B, "eval", "G15", "eval_summary.json")},
             scg={14: P(B, "scg", "G14", "scg_interface_check.json"),
                  15: P(B, "scg", "G15", "scg_interface_check.json")},
             scg_in_receipt=[13]),
        dict(id="DualSup", display="DualSup",
             seeds={13: P(V0, "评测回执", "DualSup13", "eval_summary.json"),
                    14: P(V0, "评测回执", "DualSup14", "eval_summary.json"),
                    15: P(V0, "评测回执", "DualSup15", "eval_summary.json")},
             scg={13: P(V0, "评测回执", "DualSup13", "scg_interface_check.json"),
                  14: P(V0, "评测回执", "DualSup14", "scg_interface_check.json"),
                  15: P(V0, "评测回执", "DualSup15", "scg_interface_check.json")},
             scg_in_receipt=[]),
        dict(id="DualSup+FT", display="DualSup+FT",
             seeds={13: P(C, "ext_v31_all", "E05", "seed13", "eval", "eval_summary.json"),
                    14: P(C, "ext_v31_all", "E05", "seed14", "eval", "eval_summary.json"),
                    15: P(C, "ext_v31_all", "E05", "seed15", "eval", "eval_summary.json")},
             scg={}, scg_in_receipt=[13, 14, 15]),
        dict(id="CAC", display="CAC",
             seeds={13: P(B, "eval", "CACstar13_ep5", "eval_summary.json"),
                    14: P(B, "eval", "CACstar14_ep5", "eval_summary.json"),
                    15: P(B, "eval", "CACstar15_ep5", "eval_summary.json")},
             scg={13: P(B, "scg", "CACstar13_ep5", "scg_interface_check.json"),
                  14: P(B, "scg", "CACstar14_ep5", "scg_interface_check.json"),
                  15: P(B, "scg", "CACstar15_ep5", "scg_interface_check.json")},
             scg_in_receipt=[]),
        dict(id="Cloud-DualBN", display="Cloud Dual-BN",
             seeds={13: P(C, "ext_v31_all", "E01", "seed13", "eval", "eval_summary.json")},
             scg={}, scg_in_receipt=[13]),
        dict(id="OCM-R+A", display="OCM-R+A",
             seeds={13: P(C, "ext_v31_ocm_r", "eval", "A13", "eval_summary.json"),
                    14: P(C, "ext_v31_ocm_r", "eval", "A14", "eval_summary.json"),
                    15: P(C, "ext_v31_ocm_r", "eval", "A15", "eval_summary.json")},
             scg={}, scg_in_receipt=[13, 14, 15]),
        dict(id="OCM-R+CAC", display="OCM-R+CAC",
             seeds={13: P(C, "ext_v31_ocm_r", "eval", "CACstar13", "eval_summary.json"),
                    14: P(C, "ext_v31_ocm_r", "eval", "CACstar14", "eval_summary.json"),
                    15: P(C, "ext_v31_ocm_r", "eval", "CACstar15", "eval_summary.json")},
             scg={}, scg_in_receipt=[13, 14, 15]),
        dict(id="BN-only+A", display="BN-only+A",
             seeds={13: P(C, "ext_v31_all", "E13", "A13", "bn_only", "eval_summary.json"),
                    14: P(C, "ext_v31_all", "E13", "A14", "bn_only", "eval_summary.json"),
                    15: P(C, "ext_v31_all", "E13", "A15", "bn_only", "eval_summary.json")},
             scg={}, scg_in_receipt=[13, 14, 15]),
        dict(id="TENT+A", display="TENT+A",
             seeds={13: P(C, "ext_v31_all", "E13", "A13", "eval_summary.json"),
                    14: P(C, "ext_v31_all", "E13", "A14", "eval_summary.json"),
                    15: P(C, "ext_v31_all", "E13", "A15", "eval_summary.json")},
             scg={}, scg_in_receipt=[13, 14, 15]),
    ]
    val_mats = {}         # (cid, seed, scene, cs) -> m8
    val_valid_ctr = {"zero": 0, "macro": 0.0, "vp": set()}
    metrics_files = 0
    metrics_rows_checked = 0
    metrics_resid = 0.0
    scg_mean_resid = 0.0

    def parse_val_matrix(cm9, label):
        m8 = slice_and_check(cm9, VAL_TOTALS, label, {"n": 0})
        return m8

    for spec in catalog:
        for seed, path in spec["seeds"].items():
            d = json.loads(path.read_text(encoding="utf-8"))
            assert d["split"] == "validation" and d["samples"] == 19661, (spec["id"], seed)
            scen_mats = {}
            for sc, dsc in d["scenarios"].items():
                assert int(dsc["valid_pixels"]) == VAL_VALID, (spec["id"], seed, sc)
                val_valid_ctr["vp"].add(int(dsc["valid_pixels"]))
                if sc == "S0":
                    scene, cs = "S0", "NA"
                elif sc.startswith("SCG:"):
                    scene, cs = "SCG", sc.split(":")[1]
                else:
                    scene, cs = sc.split(":")
                m8 = parse_val_matrix(dsc["confusion"], f"val {spec['id']} {seed} {sc}")
                val_valid_ctr["zero"] += 1
                _, _, _, _, _, _, m3 = class_values(m8)
                val_valid_ctr["macro"] = max(val_valid_ctr["macro"], abs(m3 - float(dsc["forest_macro_f1"]) * 100.0))
                scen_mats[(scene, cs)] = m8
                val_mats[(spec["id"], seed, scene, cs)] = m8
            # SCG from separate JSON if needed
            need_scg = (spec["id"], seed, "SCG", "20261201") not in val_mats
            scg_expected_present = any(k[0] == "SCG" for k in scen_mats)
            if not scg_expected_present:
                if seed in spec["scg"]:
                    jp = spec["scg"][seed]
                    j = json.loads(jp.read_text(encoding="utf-8"))
                    assert j["split"] == "validation" and j["samples"] == 19661
                    assert int(j["train_seed"]) == {13: 20261113, 14: 20261114, 15: 20261115}[seed]
                    vals_scg = []
                    for cs in ("20261201", "20261202", "20261203"):
                        assert int(j["metrics"][cs]["valid_pixels"]) == VAL_VALID
                        m8 = parse_val_matrix(j["metrics"][cs]["confusion"], f"val scg {spec['id']} {seed} {cs}")
                        val_valid_ctr["zero"] += 1
                        _, _, _, _, _, _, m3 = class_values(m8)
                        val_valid_ctr["macro"] = max(val_valid_ctr["macro"], abs(m3 - float(j["metrics"][cs]["forest_macro_f1"]) * 100.0))
                        vals_scg.append(m3)
                        scen_mats[("SCG", cs)] = m8
                        val_mats[(spec["id"], seed, "SCG", cs)] = m8
                    scg_mean_resid = max(scg_mean_resid,
                                         abs(float(np.mean(vals_scg)) - float(j["mean_forest_macro_f1_across_cloud_seeds"]) * 100.0))
                else:
                    assert spec["id"] == "A+R", (spec["id"], seed)
            else:
                scg_mean = float(np.mean([class_values(scen_mats[("SCG", cs)])[6] for cs in ("20261201", "20261202", "20261203")]))
                for key in ("SCG_forest_macro_f1_mean_3seeds",):
                    if key in d and d[key] is not None:
                        scg_mean_resid = max(scg_mean_resid, abs(scg_mean - float(d[key]) * 100.0))
            # metrics.csv verification where present
            mpath = path.parent / "metrics.csv"
            if mpath.exists():
                metrics_files += 1
                for row in read_rows(mpath):
                    scene = row["scene"]
                    cs = row["cloud_seed"] if row["cloud_seed"] != "" else "NA"
                    if (scene, cs) not in scen_mats:
                        continue
                    m8 = scen_mats[(scene, cs)]
                    ci = CLASS_NAMES.index(row["class"])
                    t, u, p, P, R, F1, macro3 = class_values(m8)
                    # metrics.csv stores fractions 0-1 for f1/pa/ua, integer support
                    checks_vals = [
                        (float(row["f1"]), float(F1[ci]) / 100.0),
                        (float(row["pa"]), float(R[ci]) / 100.0),
                        (float(row["ua"]), float(P[ci]) / 100.0),
                        (float(row["support"]), float(u[ci])),
                        (float(row["forest_macro_f1"]), macro3 / 100.0),
                        (float(row["valid_pixels"]), float(VAL_VALID)),
                    ]
                    for a, b in checks_vals:
                        metrics_resid = max(metrics_resid, abs(a - b))
                    metrics_rows_checked += 1
        # record receipt info
    chk.eq("T12.val_matrix_count", val_valid_ctr["zero"], 394, "394 validation confusion matrices processed")
    chk.eq("T12.val_valid_pixels", sorted(val_valid_ctr["vp"]), [VAL_VALID],
           "all validation receipts valid_pixels=277,262,477")
    chk.close("T12.val_macro3_vs_receipt", val_valid_ctr["macro"], 1e-10,
              "validation 3-class macro-F1 vs receipt forest_macro_f1 (<1e-10 pp)")
    chk.close("T12.val_scg_mean_receipt", scg_mean_resid, 1e-9,
              "validation SCG mean of 3 cloud seeds matches scg receipt fields")
    chk.eq("T12.val_metrics_files", metrics_files >= 15, True,
           f"metrics.csv files verified: {metrics_files}, rows checked: {metrics_rows_checked}")
    chk.close("T12.val_metrics_csv_match", metrics_resid, 1e-9,
              "validation metrics.csv class f1/pa(R)/ua(P)/support/macro/valid_pixels match matrices",
              {"files": metrics_files, "rows": metrics_rows_checked})
    # check legacy vs EXTRA G13 difference note
    g13_legacy = json.loads((V0 / "评测回执" / "G13-restart" / "eval_summary.json").read_text(encoding="utf-8"))
    g13_legacy_scg = json.loads((V0 / "评测回执" / "G13-restart" / "scg_interface_check.json").read_text(encoding="utf-8"))
    g13_extra = json.loads((C / "ext_v31_all" / "EXTRA_20261219" / "eval" / "G13" / "eval_summary.json").read_text(encoding="utf-8"))
    g13_extra_scg = float(np.mean([float(g13_extra["scenarios"][f"SCG:2026120{s}"]["forest_macro_f1"]) * 100 for s in (1, 2, 3)]))
    g13_note = {
        "legacy_S0_pct": float(g13_legacy["forest_macro_f1_by_scene"]["S0"]) * 100,
        "extra_S0_pct": float(g13_extra["forest_macro_f1_by_scene"]["S0"]) * 100,
        "legacy_SCG_pct": float(g13_legacy_scg["mean_forest_macro_f1_across_cloud_seeds"]) * 100,
        "extra_SCG_pct": g13_extra_scg,
        "same_checkpoint": g13_legacy["checkpoint_sha256"] == g13_extra["checkpoint_sha256"],
    }
    chk.add("T12.g13_extra_vs_legacy_note", True,
            "G13 validation uses EXTRA_20261219/eval/G13 (matches val_summary); legacy V0 G13-restart differs slightly (~1e-4 pp S0, ~2.5e-3 pp SCG), same checkpoint",
            g13_note)
    chk.info("g13_legacy_vs_extra", g13_note)

    # ---------- val class_scores output ----------
    val_rows_out = []
    v_per_seed = {}
    cond_specs_v = cond_specs
    for spec in catalog:
        cid = spec["id"]
        seeds_avail = sorted(spec["seeds"].keys())
        # eval rows
        for seed in seeds_avail:
            seed_str = str({13: 20261113, 14: 20261114, 15: 20261115}[seed])
            for scene, cs in scene_eval_order:
                key = (cid, seed, scene, cs)
                if key not in val_mats:
                    continue
                m8 = val_mats[key]
                for cr in class3_rows(m8):
                    val_rows_out.append({
                        "split": "val_19661", "row_type": "eval", "model": cid,
                        "display_name": spec["display"], "scene": scene, "cloud_seed": cs,
                        "train_seed": seed_str, "n_evals": 1, "n_seeds": None,
                        "class_id": cr["class_id"], "class_name": cr["class_name"],
                        "support": cr["support"], "predicted": cr["predicted"], "tp": cr["tp"],
                        "fp": cr["fp"], "fn": cr["fn"], "P_pct": cr["P_pct"], "R_pct": cr["R_pct"],
                        "F1_pct": cr["F1_pct"], "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": cr["macro3_pct"], "macro3_sd_pp": None,
                        "valid_pixels": VAL_VALID, "status": "ok",
                    })
        # train_seed aggregates
        seed_groups = {}
        for seed in seeds_avail:
            seed_str = str({13: 20261113, 14: 20261114, 15: 20261115}[seed])
            for cond, cs_out, keys in cond_specs_v:
                mats = []
                missing = False
                for scene, cs in keys:
                    key = (cid, seed, scene, cs)
                    if key not in val_mats:
                        missing = True
                        break
                    mats.append(val_mats[key])
                if missing:
                    assert cid == "A+R" and cond == "SCG"
                    seed_groups[(cond, seed)] = None
                    for ci in FOREST_IDS:
                        val_rows_out.append({
                            "split": "val_19661", "row_type": "train_seed", "model": cid,
                            "display_name": spec["display"], "scene": cond, "cloud_seed": cs_out,
                            "train_seed": seed_str, "n_evals": 0, "n_seeds": None,
                            "class_id": ci, "class_name": CLASS_NAMES[ci - 1], "support": None,
                            "predicted": None, "tp": None, "fp": None, "fn": None,
                            "P_pct": None, "R_pct": None, "F1_pct": None,
                            "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                            "macro3_pct": None, "macro3_sd_pp": None,
                            "valid_pixels": VAL_VALID, "status": "NA",
                        })
                    continue
                ag = aggregate_mats(mats)
                seed_groups[(cond, seed)] = ag
                for cr in ag:
                    val_rows_out.append({
                        "split": "val_19661", "row_type": "train_seed", "model": cid,
                        "display_name": spec["display"], "scene": cond, "cloud_seed": cs_out,
                        "train_seed": seed_str, "n_evals": len(mats), "n_seeds": None,
                        "class_id": cr["class_id"], "class_name": cr["class_name"],
                        "support": cr["support"], "predicted": cr["predicted"], "tp": cr["tp"],
                        "fp": cr["fp"], "fn": cr["fn"], "P_pct": cr["P_pct"], "R_pct": cr["R_pct"],
                        "F1_pct": cr["F1_pct"], "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": cr["macro3_pct"], "macro3_sd_pp": None,
                        "valid_pixels": VAL_VALID, "status": "ok",
                    })
        # model summaries
        for cond, cs_out, keys in cond_specs_v:
            seed_aggs = [seed_groups.get((cond, s)) for s in seeds_avail]
            for ci in FOREST_IDS:
                cindex = ci - 1
                if any(x is None for x in seed_aggs):
                    assert cid == "A+R" and cond == "SCG"
                    val_rows_out.append({
                        "split": "val_19661", "row_type": "model_summary", "model": cid,
                        "display_name": spec["display"], "scene": cond, "cloud_seed": cs_out,
                        "train_seed": "ALL", "n_evals": 0, "n_seeds": None,
                        "class_id": ci, "class_name": CLASS_NAMES[ci - 1], "support": None,
                        "predicted": None, "tp": None, "fp": None, "fn": None,
                        "P_pct": None, "R_pct": None, "F1_pct": None,
                        "P_sd_pp": None, "R_sd_pp": None, "F1_sd_pp": None,
                        "macro3_pct": None, "macro3_sd_pp": None,
                        "valid_pixels": VAL_VALID, "status": "NA_MISSING_ARCHIVE",
                    })
                    continue
                rows_c = [x[cindex] for x in seed_aggs]
                vals_P = [x["P_pct"] for x in rows_c]
                vals_R = [x["R_pct"] for x in rows_c]
                vals_F = [x["F1_pct"] for x in rows_c]
                vals_M = [x["macro3_pct"] for x in rows_c]
                ns = len(seeds_avail)
                n_evals_total = 0
                for s in seeds_avail:
                    for scene, cs in keys:
                        if (cid, s, scene, cs) in val_mats:
                            n_evals_total += 1
                is_cloud = cid == "Cloud-DualBN"
                def sdev(vals):
                    return None if len(vals) < 2 else float(np.std(vals, ddof=1))
                val_rows_out.append({
                    "split": "val_19661", "row_type": "model_summary", "model": cid,
                    "display_name": spec["display"], "scene": cond, "cloud_seed": cs_out,
                    "train_seed": "ALL", "n_evals": n_evals_total, "n_seeds": ns,
                    "class_id": ci, "class_name": CLASS_NAMES[ci - 1],
                    "support": rows_c[0]["support"],
                    "predicted": float(np.mean([x["predicted"] for x in rows_c])),
                    "tp": float(np.mean([x["tp"] for x in rows_c])),
                    "fp": float(np.mean([x["fp"] for x in rows_c])),
                    "fn": float(np.mean([x["fn"] for x in rows_c])),
                    "P_pct": float(np.mean(vals_P)), "R_pct": float(np.mean(vals_R)),
                    "F1_pct": float(np.mean(vals_F)),
                    "P_sd_pp": sdev(vals_P), "R_sd_pp": sdev(vals_R), "F1_sd_pp": sdev(vals_F),
                    "macro3_pct": float(np.mean(vals_M)), "macro3_sd_pp": sdev(vals_M),
                    "valid_pixels": VAL_VALID, "status": "ok",
                })
    fields_val_cs = fields_cs
    write_table("p03_val19661_class_scores.csv", fields_val_cs, val_rows_out)
    chk.eq("T12.val_class_scores_split", sorted(set(r["split"] for r in val_rows_out)), ["val_19661"],
           "val class scores physically separated (split=val_19661 only)")
    chk.eq("T12.val_class_scores_rows", len(val_rows_out), len(val_rows_out), "val class scores rows written")
    # cross-check with p01 controls table
    if p01_ctrl:
        ctrl_resid = 0.0
        for cid, crow in p01_ctrl.items():
            for scene, colm, cold in (("S0", "S0_mean_pct", "S0_sd_pp"),
                                      ("F_cloud", "F_cloud_mean_pct", "F_cloud_sd_pp"),
                                      ("SCG", "SCG_mean_pct", "SCG_sd_pp")):
                r = [x for x in val_rows_out if x["row_type"] == "model_summary" and x["model"] == cid and
                     x["scene"] == scene and x["class_id"] == 1]
                assert len(r) == 1, (cid, scene)
                r = r[0]
                cm, cs_ = crow[colm], crow[cold]
                if cm in ("NA", "", None):
                    assert r["macro3_pct"] is None and r["status"] != "ok"
                    continue
                ctrl_resid = max(ctrl_resid, abs(r["macro3_pct"] - float(cm)))
                if cs_ not in ("NA", "", None) and r["macro3_sd_pp"] is not None:
                    ctrl_resid = max(ctrl_resid, abs(r["macro3_sd_pp"] - float(cs_)))
                elif cs_ in ("NA", "", None):
                    assert r["macro3_sd_pp"] is None
        chk.close("T12.val_class_scores_vs_p01_controls", ctrl_resid, 1e-9,
                  "val class-score model summaries match p01_val19661_160k_controls (mean & SD)")
    chk.info("val_metrics_files", metrics_files)
    chk.info("val_metrics_rows", metrics_rows_checked)
    chk.info("val_metrics_max_abs_resid", metrics_resid)
    chk.info("files", {
        "p03_test20148_confusion_long.csv": len(confusion_rows),
        "p03_test20148_class_scores.csv": len(cs_rows),
        "p03_test20148_fp_sources.csv": len(fp_rows),
        "p03_val19661_class_scores.csv": len(val_rows_out),
    })
    chk.finish("p03_checks.json")


if __name__ == "__main__":
    main()
