"""Task 1.1 (P0-1): 160K formal test / validation controls / pure-160K figure tables."""
import csv
import json
import math
import statistics
import sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ROOT, A0, B, C, H, T, F, U, I, V0, TABLES_DIR, TEST_MANIFEST, VAL_MANIFEST,
    read_rows, read_matrix_csv, sha256_file, write_table, load_source_index, Checks,
)

TEST_MANIFEST_SHA = "d2424f23b4b79a92b355d451f55c5675ef190d1b97ac4281dd357ff39aa5ac44"
NORM_SHA = "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0"

METHOD_ORDER = ["A", "A+R", "G", "DualSup", "CAC"]
RAW_METHOD = {"A": "A", "A+R": "A+R", "G": "G", "DualSup": "DualSup", "CAC": "CAC*"}
DISPLAY = {"A": "Clear-Only", "A+R": "Oracle-Median", "G": "Random-Erase",
           "DualSup": "DualSup", "CAC": "CAC"}
AGG_KEY = {"A": "A", "A+R": "A+R", "G": "G", "DualSup": "DualSup", "CAC": "CAC*"}
SEEDS = ["20261113", "20261114", "20261115"]


def macro_metrics(m8, first_n=3):
    """P,R,F1 (%) and macro over forest classes from 8x8 int matrix."""
    t = np.diag(m8).astype(np.float64)
    u = m8.sum(axis=1).astype(np.float64)   # truth row sums = support
    p = m8.sum(axis=0).astype(np.float64)   # predicted column sums
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(p > 0, t / p * 100.0, np.nan)
        R = np.where(u > 0, t / u * 100.0, np.nan)
        F1 = np.where((p + u) > 0, 2 * t / (p + u) * 100.0, 0.0)
    macro = float(F1[:first_n].mean()) if np.all(u[:first_n] > 0) else float("nan")
    return P, R, F1, macro


def main():
    chk = Checks("Task 1.1 (P0-1)")
    src_rows = load_source_index()
    by_sha = {}
    for x in src_rows:
        by_sha.setdefault(x["SHA256"], x)

    idx_rows = read_rows(H / "table02_receipt_index.csv")
    byseed_rows = read_rows(H / "table02_by_seed.csv")
    agg_rows = read_rows(H / "table02_aggregate.csv")
    chk.eq("T11.byseed_rows", len(byseed_rows), 15, "table02_by_seed has 15 rows")
    chk.eq("T11.receipt_index_rows", len(idx_rows), 27, "table02_receipt_index has 27 rows")

    # ---------- verify 27 receipts ----------
    receipts = {}
    sha_ok = 0
    n_bytes_ok = 0
    n_fields_ok = 0
    for r in idx_rows:
        sha = r["summary_sha256"]
        meta = by_sha.get(sha)
        assert meta is not None, f"sha not in source index: {sha}"
        p = U / meta["包内路径"]
        assert p.exists(), f"missing receipt file {p}"
        actual_sha = sha256_file(p)
        assert actual_sha == sha, f"sha mismatch {p}"
        sha_ok += 1
        assert p.stat().st_size == int(r["summary_bytes"]), f"bytes mismatch {p}"
        n_bytes_ok += 1
        d = json.loads(p.read_text(encoding="utf-8"))
        assert d["checkpoint_sha256"] == r["checkpoint_sha256"]
        assert int(r["samples"]) == 20148 and d["samples"] == 20148
        assert d["split"] == "test"
        assert d["test_manifest_sha256"] == TEST_MANIFEST_SHA
        assert d["norm_stats_sha256"] == NORM_SHA
        assert d["checkpoint_sha256"] == r["checkpoint_sha256"]
        assert int(r["seed"]) == int(d["train_seed"])
        if r["scope"] == "S0-S3":
            assert str(d["generator"]).startswith("cloud_haze_v2")
            assert len(d["scenarios"]) == 10
        else:
            assert r["scope"] == "SCG"
            assert d["generator"] == "SatelliteCloudGenerator"
            assert set(d["metrics"].keys()) == {"20261201", "20261202", "20261203"}
            assert d["passed"] is True and d["samples"] == 20148
        n_fields_ok += 1
        receipts[(r["model"], r["scope"])] = (d, meta["包内路径"])
    chk.eq("T11.receipts_sha256_full", sha_ok, 27, "27 receipt JSON full SHA-256 match source index")
    chk.eq("T11.receipts_bytes", n_bytes_ok, 27, "27 receipt bytes match summary_bytes")
    chk.eq("T11.receipts_fields", n_fields_ok, 27, "27 receipts samples/split/manifest/norm/weights match")

    # ---------- per-seed test table ----------
    by_seed_out = []
    per_method = defaultdict(list)
    max_byseed_resid = 0.0
    receipt_ck_ok = 0
    for raw_order in byseed_rows:
        model = raw_order["model"]
        method_raw = raw_order["method"]
        internal = {v: k for k, v in RAW_METHOD.items()}[method_raw]
        seed = str(raw_order["seed"])
        assert seed == str(raw_order["seed"])
        d, idxpath = receipts[(model, "S0-S3")]
        assert d["checkpoint_sha256"] == raw_order["checkpoint_sha256"]
        s0 = macro_metrics(np.array(d["scenarios"]["S0"]["confusion"], dtype=np.int64)[1:, 1:])
        assert abs(s0[3] - d["scenarios"]["S0"]["forest_macro_f1"] * 100) < 1e-9
        S = {"S0": s0[3]}
        for sc in ("S1", "S2", "S3"):
            vals = []
            for cs in ("20261201", "20261202", "20261203"):
                key = f"{sc}:{cs}"
                m8 = np.array(d["scenarios"][key]["confusion"], dtype=np.int64)[1:, 1:]
                P, R, F1, m = macro_metrics(m8)
                assert abs(m - d["scenarios"][key]["forest_macro_f1"] * 100) < 1e-9
                vals.append(m)
            S[sc] = float(np.mean(vals))
        F_cloud = float((S["S1"] + S["S2"] + S["S3"]) / 3.0)
        assert abs(F_cloud - d["F_cloud"] * 100) < 1e-9
        scg_val = None
        scg_path = ""
        if (model, "SCG") in receipts:
            ds, scg_path = receipts[(model, "SCG")]
            assert ds["checkpoint_sha256"] == raw_order["checkpoint_sha256"]
            vals = []
            for cs in ("20261201", "20261202", "20261203"):
                m8 = np.array(ds["metrics"][cs]["confusion"], dtype=np.int64)[1:, 1:]
                P, R, F1, m = macro_metrics(m8)
                assert abs(m - ds["metrics"][cs]["forest_macro_f1"] * 100) < 1e-9
                vals.append(m)
            assert abs(float(np.mean(vals)) - ds["mean_forest_macro_f1_across_cloud_seeds"] * 100) < 1e-9
            scg_val = float(np.mean(vals))
            receipt_ck_ok += 1
        # published table02_by_seed values are fractions 0-1
        pub = {
            "S0": float(raw_order["S0"]) * 100,
            "S1": float(raw_order["S1"]) * 100,
            "S2": float(raw_order["S2"]) * 100,
            "S3": float(raw_order["S3"]) * 100,
            "F_cloud": float(raw_order["F_cloud"]) * 100,
        }
        if raw_order["SCG"] != "":
            pub["SCG"] = float(raw_order["SCG"]) * 100
        mine = {"S0": S["S0"], "S1": S["S1"], "S2": S["S2"], "S3": S["S3"], "F_cloud": F_cloud}
        if scg_val is not None:
            mine["SCG"] = scg_val
        row_resid = 0.0
        for k, v in pub.items():
            assert k in mine, (model, k)
            row_resid = max(row_resid, abs(mine[k] - v))
        max_byseed_resid = max(max_byseed_resid, row_resid)
        rec = {
            "internal_id": internal, "display_name": DISPLAY[internal], "model": model,
            "raw_method": method_raw, "split": "test_20148", "samples": 20148, "budget": "160k",
            "train_seed": seed, "S0_pct": S["S0"], "S1_pct": S["S1"], "S2_pct": S["S2"],
            "S3_pct": S["S3"], "F_cloud_pct": F_cloud, "SCG_pct": scg_val,
            "checkpoint_sha256": raw_order["checkpoint_sha256"],
            "test_manifest_sha256": TEST_MANIFEST_SHA, "norm_stats_sha256": NORM_SHA,
            "generator": d["generator"], "summary_sha256": None, "scg_summary_sha256": None,
        }
        # fill actual receipt hashes from index rows
        for r2 in idx_rows:
            if r2["model"] == model and r2["scope"] == "S0-S3":
                rec["summary_sha256"] = r2["summary_sha256"]
            if r2["model"] == model and r2["scope"] == "SCG":
                rec["scg_summary_sha256"] = r2["summary_sha256"]
        rec["summary_path_in_index"] = receipts[(model, "S0-S3")][1]
        rec["scg_path_in_index"] = receipts[(model, "SCG")][1] if (model, "SCG") in receipts else "NA"
        rec["by_seed_max_abs_residual_pp"] = row_resid
        by_seed_out.append(rec)
        per_method[internal].append(rec)

    # sort output by doc method order & seed
    by_seed_out.sort(key=lambda r: (METHOD_ORDER.index(r["internal_id"]), SEEDS.index(r["train_seed"])))
    fields_byseed = ["internal_id", "display_name", "model", "raw_method", "split", "samples", "budget",
                     "train_seed", "S0_pct", "S1_pct", "S2_pct", "S3_pct", "F_cloud_pct", "SCG_pct",
                     "checkpoint_sha256", "test_manifest_sha256", "norm_stats_sha256", "generator",
                     "summary_path_in_index", "scg_path_in_index", "summary_sha256", "scg_summary_sha256",
                     "by_seed_max_abs_residual_pp"]
    write_table("p01_test20148_160k_by_seed.csv", fields_byseed, by_seed_out)
    chk.close("T11.byseed_table_residual", max_byseed_resid, 1e-10,
              "S0/S1/S2/S3/F_cloud/SCG recomputed from 27 JSON receipts vs table02_by_seed (<1e-10 pp)",
              {"rows": len(by_seed_out), "scg_receipts_verified": receipt_ck_ok})
    # ---------- summary table vs table02_aggregate ----------
    agg = {r["method"]: r for r in agg_rows}
    chk.eq("T11.two_69_970_full_precision_distinct",
           abs(float(agg["DualSup"]["F_cloud"]) * 100 - float(agg["CAC*"]["F_cloud"]) * 100) > 1e-12, True,
           "DualSup vs CAC F_cloud stored at full precision are distinct (both round to 69.970)")
    cols = ["S0", "S1", "S2", "S3", "F_cloud", "SCG"]
    summary_out = []
    max_agg_resid = 0.0
    for internal in METHOD_ORDER:
        rs = [r for r in by_seed_out if r["internal_id"] == internal]
        assert len(rs) == 3 and [r["train_seed"] for r in rs] == SEEDS
        row = {"internal_id": internal, "display_name": DISPLAY[internal], "n_seeds": 3,
               "seeds": ";".join(SEEDS), "split": "test_20148", "samples": 20148, "budget": "160k"}
        a = agg[AGG_KEY[internal]]
        resid = 0.0
        for c in cols:
            vals = [r[c + "_pct"] for r in rs]
            if any(v is None for v in vals):
                row[c + "_mean_pct"] = None
                row[c + "_sd_pp"] = None
                assert a[c] == "" and a[c + "_sample_sd"] == ""
                continue
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            row[c + "_mean_pct"] = mean
            row[c + "_sd_pp"] = sd
            resid = max(resid, abs(mean - float(a[c]) * 100), abs(sd - float(a[c + "_sample_sd"]) * 100))
        row["aggregate_table_max_abs_residual_pp"] = resid
        max_agg_resid = max(max_agg_resid, resid)
        summary_out.append(row)
    fields_summary = ["internal_id", "display_name", "n_seeds", "seeds", "split", "samples", "budget"]
    for c in cols:
        fields_summary += [c + "_mean_pct", c + "_sd_pp"]
    fields_summary.append("aggregate_table_max_abs_residual_pp")
    write_table("p01_test20148_160k_summary.csv", fields_summary, summary_out)
    chk.close("T11.summary_vs_aggregate", max_agg_resid, 1e-10,
              "5 method mean/SD(ddof=1) vs table02_aggregate.csv (<1e-10 pp)")

    # ---------- zero 20k / TSViT contamination in test tables ----------
    blob_test = json.dumps([by_seed_out, summary_out], ensure_ascii=False)
    n_20k = sum(1 for r in by_seed_out if str(r["budget"]) != "160k") + sum(1 for r in summary_out if str(r["budget"]) != "160k")
    chk.eq("T11.no_20k_rows_test", n_20k, 0, "formal test tables contain 0 rows with budget != 160k")
    chk.eq("T11.no_tsvit_test", ("TSViT" in blob_test) or ("20k" in blob_test), False,
           "formal test tables contain no TSViT/20k tokens")
    chk.eq("T11.only_5_models_test", sorted(set(r["internal_id"] for r in by_seed_out)), sorted(METHOD_ORDER),
           "formal test table contains exactly 5 160K full models")

    # ---------- validation controls ----------
    val_rows = read_rows(H / "val_summary.csv")
    val160 = [r for r in val_rows if r["budget"] == "160k"]
    assert len(val160) == 10, len(val160)
    chk.eq("T11.val_summary_160k_rows", len(val160), 10, "val_summary budget=160k gives 10 rows")
    chk.eq("T11.val_summary_no_20k_or_tsvit_in_160k",
           any(("TSViT" in r["method"]) or (r["budget"] != "160k") for r in val160), False,
           "no TSViT or 20k row in selected val_summary 160k rows")
    vs = {r["method"]: r for r in val160}
    assert len(vs) == 10

    vbin = read_rows(F / "val_bins.csv")
    vbin_sel = {}
    for r in vbin:
        if r["budget"] == "160k" and r["metric"] == "forest_macro_f1" and r["bin"] == "M > 0.9":
            assert r["method"] not in vbin_sel
            vbin_sel[r["method"]] = r
    chk.eq("T11.val_bins_Mgt09_160k_rows", len(vbin_sel), 9, "val_bins M>0.9 forest_macro_f1 budget=160k gives 9 rows")
    chk.eq("T11.val_bins_no_20k", any(r["budget"] != "160k" for r in vbin_sel.values()), False,
           "selected val_bins rows all budget=160k")
    chk.eq("T11.val_bins_no_tsvit", any("TSViT" in r["method"] for r in vbin_sel.values()), False,
           "selected val_bins rows contain no TSViT")

    # A/CAC SCG from B/scg
    def scg_from_b(model_dirs):
        vals = []
        for d in model_dirs:
            j = json.loads((B / "scg" / d / "scg_interface_check.json").read_text(encoding="utf-8"))
            assert j["split"] == "validation" and j["samples"] == 19661
            vals.append(float(j["mean_forest_macro_f1_across_cloud_seeds"]) * 100.0)
        return float(np.mean(vals)), float(np.std(vals, ddof=1)), vals

    a_scg = scg_from_b(["A13", "A14", "A15"])
    cac_scg = scg_from_b(["CACstar13_ep5", "CACstar14_ep5", "CACstar15_ep5"])
    # G SCG from val_summary should equal EXTRA G13 + G14/G15 scg receipts
    g13_scg_j = json.loads((C / "ext_v31_all" / "EXTRA_20261219" / "eval" / "G13" / "eval_summary.json").read_text(encoding="utf-8"))
    g13_scg_vals = [float(g13_scg_j["scenarios"][f"SCG:2026120{s}"]["forest_macro_f1"]) * 100 for s in (1, 2, 3)]
    g13_scg = float(np.mean(g13_scg_vals))
    g14_scg = float(json.loads((B / "scg" / "G14" / "scg_interface_check.json").read_text(encoding="utf-8"))["mean_forest_macro_f1_across_cloud_seeds"]) * 100
    g15_scg = float(json.loads((B / "scg" / "G15" / "scg_interface_check.json").read_text(encoding="utf-8"))["mean_forest_macro_f1_across_cloud_seeds"]) * 100
    g_scg_calc = [g13_scg, g14_scg, g15_scg]
    g_scg_mean = float(np.mean(g_scg_calc))
    g_scg_sd = float(np.std(g_scg_calc, ddof=1))

    # DualSup non-FT from V0 receipts/summary
    v0_summary = read_rows(V0 / "ForTy全量验证汇总.csv")
    v0s = {r["model"]: r for r in v0_summary}
    ds_recs = {}
    for s in (13, 14, 15):
        d = json.loads((V0 / "评测回执" / f"DualSup{s}" / "eval_summary.json").read_text(encoding="utf-8"))
        assert d["split"] == "validation" and d["samples"] == 19661
        ds_recs[s] = d
    ds_s0 = [float(ds_recs[s]["forest_macro_f1_by_scene"]["S0"]) * 100 for s in (13, 14, 15)]
    ds_f = [float(ds_recs[s]["F_cloud"]) * 100 for s in (13, 14, 15)]
    ds_scg_vals = []
    for s in (13, 14, 15):
        j = json.loads((V0 / "评测回执" / f"DualSup{s}" / "scg_interface_check.json").read_text(encoding="utf-8"))
        assert j["split"] == "validation" and j["samples"] == 19661
        ds_scg_vals.append(float(j["mean_forest_macro_f1_across_cloud_seeds"]) * 100)
    # verify V0 summary rows exactly reproduce receipt values
    v0_max_resid = 0.0
    for s in (13, 14, 15):
        row = v0s[f"DualSup{s}"]
        v0_max_resid = max(v0_max_resid,
                           abs(float(row["S0"]) * 100 - ds_s0[s - 13]),
                           abs(float(row["F_cloud"]) * 100 - ds_f[s - 13]),
                           abs(float(row["SCG"]) * 100 - ds_scg_vals[s - 13]))
    chk.close("T11.dualsup_v0_summary_vs_receipts", v0_max_resid, 1e-9,
              "V0 ForTy全量验证汇总.csv DualSup13-15 matches V0 receipts")
    # gpt per-seed F_cloud strings 69.5631 / 69.2415 / 69.8908 (4 dp)
    doc_ds_f = [69.5631, 69.2415, 69.8908]
    ds_f4_resid = max(abs(round(v, 4) - d) for v, d in zip(ds_f, doc_ds_f))
    chk.close("T11.dualsup_nft_Fcloud_doc", ds_f4_resid, 1e-9,
              "DualSup non-FT per-seed F_cloud rounds to 69.5631/69.2415/69.8908 (4 dp)",
              {"values": ds_f})
    history = {r["method"]: r for r in read_rows(H / "historical_validation.csv") if r["budget"] == "160k"}

    control_specs = [
        dict(id="A", display="Clear-Only", vs="A (pure, legacy)", block="A1", scg="B_SCG", bins="A (pure, legacy)"),
        dict(id="A+R", display="Oracle-Median", vs="Oracle-R + A (legacy)", block="B1", scg=None, bins=None),
        dict(id="G", display="Random-Erase", vs="G (legacy)", block="A1", scg="VAL_SUMMARY", bins="G (legacy)"),
        dict(id="DualSup", display="DualSup", vs=None, block=None, scg="V0", bins=None),
        dict(id="DualSup+FT", display="DualSup+FT", vs="DualSup-Matched", block="A1", scg="VAL_SUMMARY", bins="DualSup-Matched"),
        dict(id="CAC", display="CAC", vs="CAC* (pure, legacy)", block="A1", scg="B_SCG", bins="CAC* (pure, legacy)"),
        dict(id="Cloud-DualBN", display="Cloud Dual-BN", vs="Cloud Dual-BN", block="A1", scg="VAL_SUMMARY", bins="Cloud Dual-BN"),
        dict(id="OCM-R+A", display="OCM-R+A", vs="OCM-R + A (E10)", block="B1", scg="VAL_SUMMARY", bins="OCM-R + A (E10)"),
        dict(id="OCM-R+CAC", display="OCM-R+CAC", vs="OCM-R + CAC* (E11)", block="B1", scg="VAL_SUMMARY", bins="OCM-R + CAC* (E11)"),
        dict(id="BN-only+A", display="BN-only+A", vs="BN-only + A", block="B2", scg="VAL_SUMMARY", bins="BN-only + A"),
        dict(id="TENT+A", display="TENT+A", vs="TENT-PostUpdate + A", block="B2", scg="VAL_SUMMARY", bins="TENT-PostUpdate + A"),
    ]
    doc_ref = {
        "A": (70.101, 45.741, 39.777, 18.925),
        "A+R": (70.101, 63.463, None, None),
        "G": (69.725, 52.030, 48.009, 32.557),
        "DualSup+FT": (70.160, 69.421, 65.129, 69.015),
        "CAC": (70.166, 69.153, 64.826, 68.425),
        "Cloud-DualBN": (70.312, 68.971, 65.100, 68.388),
        "OCM-R+A": (69.527, 50.966, 58.861, 27.039),
        "OCM-R+CAC": (69.660, 67.511, 65.185, 66.452),
        "BN-only+A": (68.035, 47.311, 45.415, 27.863),
        "TENT+A": (68.037, 47.312, 45.418, 27.863),
    }
    controls_out = []
    max_doc_resid = 0.0
    for spec in control_specs:
        cid = spec["id"]
        if cid == "DualSup":
            s0m, s0sd = float(np.mean(ds_s0)), float(np.std(ds_s0, ddof=1))
            fm, fsd = float(np.mean(ds_f)), float(np.std(ds_f, ddof=1))
            scgm, scgsd = float(np.mean(ds_scg_vals)), float(np.std(ds_scg_vals, ddof=1))
            row = {
                "control_id": cid, "display_name": spec["display"], "method_in_val_summary": "NA (not in val_summary)",
                "canonical_method": "DualSup", "block": "NA", "split": "val_19661", "samples": 19661,
                "budget": "160k", "n_seeds": 3, "seeds": ";".join(SEEDS),
                "S0_mean_pct": s0m, "S0_sd_pp": s0sd, "F_cloud_mean_pct": fm, "F_cloud_sd_pp": fsd,
                "SCG_mean_pct": scgm, "SCG_sd_pp": scgsd,
                "M_gt_0.9_mean_pct": None, "M_gt_0.9_sd_pp": None,
                "source_S0_F": "V0/ForTy全量验证汇总.csv + V0/评测回执/DualSup13-15 eval_summary.json",
                "source_SCG": "V0/评测回执/DualSup13-15 scg_interface_check.json",
                "source_bins": "NA (not present in F/val_bins.csv)",
                "notes": "non-FT DualSup; S0/F_cloud/SCG recomputed from receipts; M>0.9 not archived; SCG is an addition beyond gpt table (available from V0 scg receipts)",
            }
        else:
            vr = vs[spec["vs"]]
            assert vr["budget"] == "160k" and "TSViT" not in vr["method"]
            s0m = float(vr["S0_mean_pct"])
            s0sd = float(vr["S0_sd_pct"]) if vr["S0_sd_pct"] != "" else None
            fm = float(vr["F_cloud_mean_pct"])
            fsd = float(vr["F_cloud_sd_pct"]) if vr["F_cloud_sd_pct"] != "" else None
            scgm = float(vr["SCG_mean_pct"]) if vr["SCG_mean_pct"] != "" else None
            scgsd = float(vr["SCG_sd_pct"]) if vr["SCG_sd_pct"] != "" else None
            src_s0f = "H/val_summary.csv budget=160k"
            src_scg = "H/val_summary.csv budget=160k" if scgm is not None else "NA"
            if spec["scg"] == "B_SCG":
                assert cid in ("A", "CAC") and scgm is None
                m, sd, _vals = a_scg if cid == "A" else cac_scg
                scgm, scgsd = m, sd
                src_scg = ("B/scg/A13-15 scg_interface_check.json" if cid == "A"
                           else "B/scg/CACstar13_ep5..15 scg_interface_check.json")
            elif cid == "Cloud-DualBN":
                assert int(vr["n_seeds"]) == 1
                s0sd = fsd = scgsd = None
                src_s0f = "H/val_summary.csv budget=160k (n=1; SD blank)"
            elif spec["scg"] == "VAL_SUMMARY":
                if cid == "G":
                    # cross-check against EXTRA G13 + G14/G15 scg receipts
                    chk.close("T11.g_scg_val_summary_vs_receipts",
                              max(abs(scgm - g_scg_mean), abs(scgsd - g_scg_sd)), 1e-9,
                              "val_summary G SCG mean/SD equals EXTRA G13 + B/scg G14/G15")
                src_scg = "H/val_summary.csv budget=160k"
            if spec["scg"] is None:
                assert scgm is None and scgsd is None
                src_scg = "NA (blank in val_summary; no archived SCG eval for A+R)"
            bm = bsd = None
            if spec["bins"] is None:
                src_bins = "NA (no row in F/val_bins.csv)"
            else:
                br = vbin_sel[spec["bins"]]
                bm = float(br["mean_pct"])
                bsd = float(br["sd_pct"]) if br["sd_pct"] != "" else None
                if cid == "Cloud-DualBN":
                    assert br["sd_pct"] == ""
                src_bins = "F/val_bins.csv budget=160k metric=forest_macro_f1 bin='M > 0.9'"
            row = {
                "control_id": cid, "display_name": spec["display"], "method_in_val_summary": spec["vs"],
                "canonical_method": cid, "block": spec["block"], "split": "val_19661", "samples": 19661,
                "budget": "160k", "n_seeds": int(vr["n_seeds"]), "seeds": vr["seeds"],
                "S0_mean_pct": s0m, "S0_sd_pp": s0sd, "F_cloud_mean_pct": fm, "F_cloud_sd_pp": fsd,
                "SCG_mean_pct": scgm, "SCG_sd_pp": scgsd,
                "M_gt_0.9_mean_pct": bm, "M_gt_0.9_sd_pp": bsd,
                "source_S0_F": src_s0f, "source_SCG": src_scg, "source_bins": src_bins,
                "notes": ("M>0.9 NA (absent from val_bins)" if cid in ("A+R",) else
                          ("SCG NA: not archived for A+R" if cid == "A+R" else "")),
            }
        # doc reconciliation
        if cid in doc_ref:
            ref = doc_ref[cid]
            for val, r in zip([row["S0_mean_pct"], row["F_cloud_mean_pct"], row["SCG_mean_pct"], row["M_gt_0.9_mean_pct"]], ref):
                if r is not None:
                    assert val is not None
                    max_doc_resid = max(max_doc_resid, abs(val - r))
        controls_out.append(row)
    chk.close("T11.val_controls_doc_rounding", max_doc_resid, 0.0006,
              "11 validation controls match gpt §1.2 table values (3-decimal rounding tolerance)",
              {"max_abs_resid": max_doc_resid})
    # historical_validation 160k rows reconciliation
    hist_resid = 0.0
    for cid, hkey in (("A", "A"), ("CAC", "CAC")):
        row = [r for r in controls_out if r["control_id"] == cid][0]
        hr = history[hkey]
        for mine_k, hk in (("S0_mean_pct", "S0_mean"), ("S0_sd_pp", "S0_sd"),
                           ("F_cloud_mean_pct", "Fcloud_mean"), ("F_cloud_sd_pp", "Fcloud_sd"),
                           ("SCG_mean_pct", "SCG_mean"), ("SCG_sd_pp", "SCG_sd")):
            hist_resid = max(hist_resid, abs(float(row[mine_k]) - float(hr[hk])))
    chk.close("T11.val_controls_historical_validation", hist_resid, 0.0006,
              "A/CAC 160k validation controls match H/historical_validation.csv (3-decimal)",
              {"max_abs_resid": hist_resid})
    fields_ctrl = ["control_id", "display_name", "method_in_val_summary", "canonical_method", "block",
                   "split", "samples", "budget", "n_seeds", "seeds",
                   "S0_mean_pct", "S0_sd_pp", "F_cloud_mean_pct", "F_cloud_sd_pp",
                   "SCG_mean_pct", "SCG_sd_pp", "M_gt_0.9_mean_pct", "M_gt_0.9_sd_pp",
                   "source_S0_F", "source_SCG", "source_bins", "notes"]
    write_table("p01_val19661_160k_controls.csv", fields_ctrl, controls_out)
    chk.eq("T11.val_controls_rows", len(controls_out), 11, "11 validation control rows")
    chk.eq("T11.val_controls_budget_160k", all(r["budget"] == "160k" for r in controls_out), True,
           "all validation control rows budget=160k")
    chk.eq("T11.val_controls_no_tsvit_20k",
           any(("TSViT" in json.dumps(r, ensure_ascii=False)) or ("20k" in json.dumps(r, ensure_ascii=False)) for r in controls_out),
           False, "validation controls contain no TSViT/20k rows")
    chk.eq("T11.val_controls_split", sorted(set(r["split"] for r in controls_out)), ["val_19661"],
           "validation controls all split=val_19661 (physical separation from test)")
    chk.eq("T11.val_controls_n1_sd_blank",
           [controls_out[6]["S0_sd_pp"], controls_out[6]["F_cloud_sd_pp"], controls_out[6]["SCG_sd_pp"],
            controls_out[6]["M_gt_0.9_sd_pp"]],
           [None, None, None, None], "Cloud Dual-BN single seed SD left blank")

    # ---------- Fig 4a/b curves ----------
    curves = read_rows(F / "ForTy_curves.csv")
    chk.eq("T11.forty_curves_rows", len(curves), 50, "F/ForTy_curves.csv has 50 rows")
    fam_map = [
        ("A", "Clear-Only", "A_AR/A", "A"),
        ("AR", "Oracle-Median", "A_AR/AR", "AR"),
        ("G", "Random-Erase", "G", "G"),
        ("DualSup", "DualSup", "DualSup", "DualSup"),
        ("CACstar", "CAC", "CAC", "CACstar"),
    ]
    curve_index = {(r["family"], r["coverage"], r["alpha_op"]): r for r in curves}
    raw_cache = {}
    for _fam, _disp, sub, _rf in fam_map:
        cb = read_rows(T / "forty" / "coverage" / sub / "curves_by_training_seed.csv")
        ap = read_rows(T / "forty" / "coverage" / sub / "all_points_by_cloud_seed.csv")
        raw_cache[_fam] = (cb, ap)

    def raw_check(panel_metric, fam, cov, alpha, frow):
        cb, ap = raw_cache[fam]
        metric = panel_metric
        sdcol = metric + "_sample_sd"
        # curves_by_training_seed: 3 models per cell
        crows = [r for r in cb if r["coverage"] == cov and r["alpha_op"] == alpha]
        assert len(crows) == 3, (fam, cov, alpha, len(crows))
        vals = [float(r[metric]) for r in crows]
        resid = max(abs(statistics.mean(vals) - float(frow[metric])),
                    abs(statistics.stdev(vals) - float(frow[sdcol])))
        # all_points_by_cloud_seed: average cloud seeds per model, then compare per model with cb
        arows = [r for r in ap if r["coverage"] == cov and r["alpha_op"] == alpha]
        by_model = defaultdict(list)
        for r in arows:
            by_model[r["model"]].append(r)
        assert len(by_model) == 3, (fam, cov, alpha, by_model.keys())
        cb_by_model = {r["model"]: r for r in crows}
        for m, rows_m in by_model.items():
            assert len(rows_m) == 3, (fam, cov, alpha, m, len(rows_m))
            # heatmap only exists for cloud_seed 20261201 but the selected curve/anchor cells have 3 cloud seeds
            mv = statistics.mean(float(x[metric]) for x in rows_m)
            resid = max(resid, abs(mv - float(cb_by_model[m][metric])))
        return resid

    fig_rows = []
    max_raw_resid = 0.0
    for fam, disp, sub, rf in fam_map:
        for cov in ["0.2", "0.4", "0.6", "0.8"]:
            alpha = "0.6"
            frow = curve_index[(fam, cov, alpha)]
            assert frow["S3"] != "" and frow["S3_sample_sd"] != ""
            rr = raw_check("S3", fam, cov, alpha, frow)
            max_raw_resid = max(max_raw_resid, rr)
            fig_rows.append({
                "panel": "a", "panel_id": "fig4a_S3_vs_coverage", "family": fam, "display_name": disp,
                "coverage": float(cov), "alpha_op": float(alpha), "train_seeds": int(frow["train_seeds"]),
                "metric": "S3", "mean_pct": float(frow["S3"]) * 100.0,
                "sd_pp": float(frow["S3_sample_sd"]) * 100.0,
                "source_file": "ForTy---TSViT-/.../07_ruan_transfer/data/ForTy_curves.csv",
                "raw_crosscheck_max_abs_diff_pp": rr,
            })
        for alpha in ["0.25", "0.35", "0.5", "0.6", "0.75", "0.85", "0.9"]:
            cov = "0.4"
            frow = curve_index[(fam, cov, alpha)]
            assert frow["F_cloud"] != "" and frow["F_cloud_sample_sd"] != ""
            rr = raw_check("F_cloud", fam, cov, alpha, frow)
            max_raw_resid = max(max_raw_resid, rr)
            fig_rows.append({
                "panel": "b", "panel_id": "fig4b_Fcloud_vs_alpha", "family": fam, "display_name": disp,
                "coverage": float(cov), "alpha_op": float(alpha), "train_seeds": int(frow["train_seeds"]),
                "metric": "F_cloud", "mean_pct": float(frow["F_cloud"]) * 100.0,
                "sd_pp": float(frow["F_cloud_sample_sd"]) * 100.0,
                "source_file": "ForTy---TSViT-/.../07_ruan_transfer/data/ForTy_curves.csv",
                "raw_crosscheck_max_abs_diff_pp": rr,
            })
    fields_curves = ["panel", "panel_id", "family", "display_name", "coverage", "alpha_op",
                     "train_seeds", "metric", "mean_pct", "sd_pp", "source_file",
                     "raw_crosscheck_max_abs_diff_pp"]
    write_table("p01_fig4_curves_160k.csv", fields_curves, fig_rows)
    chk.eq("T11.fig4_curves_rows", len(fig_rows), 55, "Fig4a/b pure-160K rows: 5x4 + 5x7 = 55")
    chk.close("T11.fig4_curves_raw_crosscheck", max_raw_resid, 1e-9,
              "ForTy_curves curves match raw T/forty/coverage curves_by_training_seed & all_points_by_cloud_seed",
              {"max_abs_diff": max_raw_resid})
    chk.eq("T11.fig4_curves_no_20k_tsvit",
           any(("TSViT" in json.dumps({k: v for k, v in r.items() if k != "source_file"}, ensure_ascii=False)) or
               ("20k" in json.dumps({k: v for k, v in r.items() if k != "source_file"}, ensure_ascii=False)) for r in fig_rows),
           False, "Fig4 curves table has no TSViT/20k rows (source path excluded)")

    # ---------- Fig 4c grid ----------
    grid = read_rows(F / "ForTy_grid.csv")
    chk.eq("T11.forty_grid_rows", len(grid), 84, "F/ForTy_grid.csv has 84 rows (all parts)")
    chk.eq("T11.forty_grid_cloud_seed", sorted(set(r["cloud_seed"] for r in grid)), ["20261201"],
           "ForTy_grid all rows cloud_seed=20261201")
    chk.eq("T11.forty_grid_models", sorted(set(r["model"] for r in grid)),
           ["CACstar13", "CACstar14", "CACstar15"], "ForTy_grid has 3 CACstar models")
    raw_hm = read_matrix_csv(T / "forty" / "coverage" / "CAC" / "heatmap_seed20261201.csv")
    chk.eq("T11.forty_grid_equals_raw_CAC_heatmap", read_matrix_csv(F / "ForTy_grid.csv") == raw_hm, True,
           "F/ForTy_grid.csv byte-content equals raw CAC heatmap_seed20261201.csv")
    cells = defaultdict(dict)
    for r in grid:
        key = (r["coverage"], r["alpha_op"])
        assert r["model"] not in cells[key]
        cells[key][r["model"]] = r
    chk.eq("T11.forty_grid_unique_cells", len(cells), 28, "ForTy_grid covers all 4x7=28 cells")
    chk.eq("T11.forty_grid_3_models_per_cell", all(len(v) == 3 for v in cells.values()), True,
           "each grid cell has all 3 CACstar models")
    grid_out = []
    for (cov, alpha), dct in sorted(cells.items(), key=lambda kv: (float(kv[0][0]), float(kv[0][1]))):
        parts = set(r["part"] for r in dct.values())
        assert len(parts) == 1
        part = list(parts)[0]
        s3 = {m: float(dct[m]["S3"]) * 100.0 for m in ["CACstar13", "CACstar14", "CACstar15"]}

        def mean_if_all(col):
            vals_c = [dct[m][col] for m in sorted(dct)]
            if any(v == "" for v in vals_c):
                return None
            return float(np.mean([float(v) * 100.0 for v in vals_c]))

        vals = [s3[m] for m in ["CACstar13", "CACstar14", "CACstar15"]]
        grid_out.append({
            "coverage": float(cov), "alpha_op": float(alpha), "part": part, "n_models": 3,
            "models": "CACstar13;CACstar14;CACstar15",
            "S3_CACstar13_pct": s3["CACstar13"], "S3_CACstar14_pct": s3["CACstar14"],
            "S3_CACstar15_pct": s3["CACstar15"],
            "S1_mean_pct": mean_if_all("S1"), "S2_mean_pct": mean_if_all("S2"),
            "S3_mean_pct": float(np.mean(vals)), "S3_sd_pp": float(np.std(vals, ddof=1)),
            "F_cloud_mean_pct": mean_if_all("F_cloud"),
        })
    fields_grid = ["coverage", "alpha_op", "part", "n_models", "models",
                   "S3_CACstar13_pct", "S3_CACstar14_pct", "S3_CACstar15_pct",
                   "S1_mean_pct", "S2_mean_pct", "S3_mean_pct", "S3_sd_pp", "F_cloud_mean_pct"]
    write_table("p01_fig4_grid_160k.csv", fields_grid, grid_out)
    chk.eq("T11.fig4_grid_rows", len(grid_out), 28, "Fig4c pure-160K grid has 28 cells")

    # ---------- Fig 4d bins ----------
    b160 = read_rows(F / "bins_160k.csv")
    bbs = read_rows(F / "bins_by_seed.csv")
    chk.eq("T11.bins_160k_rows", len(b160), 28, "F/bins_160k.csv has 7 methods x 4 bins = 28 rows")
    chk.eq("T11.bins_by_seed_rows", len(bbs), 76, "F/bins_by_seed.csv has 76 rows")
    chk.eq("T11.bins_160k_budget", sorted(set(r["budget"] for r in b160)), ["160k"],
           "bins_160k all budget=160k")
    chk.eq("T11.bins_160k_metric", sorted(set(r["metric"] for r in b160)), ["forest_macro_f1"],
           "bins_160k all metric=forest_macro_f1")
    chk.eq("T11.bins_by_seed_budget", sorted(set(r["budget"] for r in bbs)), ["160k"],
           "bins_by_seed all budget=160k")
    bin_order = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]
    bins_disp = {
        "DualSup-Matched": ("DualSup+FT", "DualSup+FT"),
        "CAC* (pure, legacy)": ("CAC", "CAC"),
        "Cloud Dual-BN": ("Cloud-DualBN", "Cloud Dual-BN"),
        "OCM-R + CAC* (E11)": ("OCM-R+CAC", "OCM-R+CAC"),
        "OCM-R + A (E10)": ("OCM-R+A", "OCM-R+A"),
        "BN-only + A": ("BN-only+A", "BN-only+A"),
        "TENT-PostUpdate + A": ("TENT+A", "TENT+A"),
    }
    method_seq = []
    for r in b160:
        if r["method"] not in method_seq:
            method_seq.append(r["method"])
    chk.eq("T11.bins_160k_methods", len(method_seq), 7, "bins_160k has 7 methods")
    by_seed_grp = defaultdict(list)
    for r in bbs:
        by_seed_grp[(r["method"], r["bin"])].append(r)
    n_pixels_ref = {}
    bins_out = []
    max_bins_resid = 0.0
    for m in method_seq:
        for b in bin_order:
            row = [r for r in b160 if r["method"] == m and r["bin"] == b]
            assert len(row) == 1, (m, b, len(row))
            row = row[0]
            grp = by_seed_grp[(m, b)]
            assert len(grp) == int(row["n_seeds"]), (m, b, len(grp), row["n_seeds"])
            vals = [float(x["value_pct"]) for x in grp]
            if len(vals) == 1:
                mean_r, sd_r = vals[0], None
                assert row["sd_pct"] == ""
            else:
                mean_r, sd_r = statistics.mean(vals), statistics.stdev(vals)
                assert row["sd_pct"] != ""
                max_bins_resid = max(max_bins_resid, abs(sd_r - float(row["sd_pct"])))
            max_bins_resid = max(max_bins_resid, abs(mean_r - float(row["mean_pct"])))
            npx_set = set(int(x["n_pixels"]) for x in grp)
            assert len(npx_set) == 1
            npx = npx_set.pop()
            n_pixels_ref[b] = npx
            bins_out.append({
                "method_raw": m, "method_id": bins_disp[m][0], "display_name": bins_disp[m][1],
                "block": row["block"], "budget": row["budget"], "n_seeds": int(row["n_seeds"]),
                "seeds": row["seeds"], "metric": row["metric"], "bin": b,
                "mean_pct": float(row["mean_pct"]), "sd_pp": float(row["sd_pct"]) if row["sd_pct"] != "" else None,
                "n_pixels": npx, "n_pixels_seed_consistent": 1,
                "recalc_from_by_seed_abs_diff_pp": abs(mean_r - float(row["mean_pct"])),
                "source_file": "ForTy---TSViT-/.../07_ruan_transfer/data/bins_160k.csv + bins_by_seed.csv",
            })
    fields_bins = ["method_raw", "method_id", "display_name", "block", "budget", "n_seeds", "seeds",
                   "metric", "bin", "mean_pct", "sd_pp", "n_pixels", "n_pixels_seed_consistent",
                   "recalc_from_by_seed_abs_diff_pp", "source_file"]
    write_table("p01_fig4_bins_160k.csv", fields_bins, bins_out)
    chk.eq("T11.fig4_bins_rows", len(bins_out), 28, "Fig4d pure-160K bins table has 28 rows")
    chk.close("T11.fig4_bins_recalc", max_bins_resid, 1e-10,
              "bins_160k mean/SD reproduced from bins_by_seed 76 rows (<1e-10 pp)")
    chk.eq("T11.fig4_bins_n_pixels_consistent",
           len(n_pixels_ref) == 4 and n_pixels_ref["M <= 0.1"] == 930515088 and
           n_pixels_ref["0.1 < M <= 0.5"] == 322683241 and
           n_pixels_ref["0.5 < M <= 0.9"] == 335799325 and n_pixels_ref["M > 0.9"] == 906364639, True,
           "bins_by_seed n_pixels consistent per bin and equals expected")
    # A/G supplementary EXTRA combined vs val_bins
    extra_bins = read_rows(C / "ext_v31_all" / "EXTRA_20261219" / "combined_q01e_plus_ABG_binned_summary.csv")
    vb_all = read_rows(F / "val_bins.csv")
    extra_resid = 0.0
    n_pair = 0
    for r in vb_all:
        if r["budget"] != "160k" or r["metric"] != "forest_macro_f1":
            continue
        cand = [x for x in extra_bins
                if x["budget"] == "160k" and x["metric"] == "forest_macro_f1" and
                x["method"] == r["method"] and x["bin"] == r["bin"]]
        if len(cand) == 1:
            n_pair += 1
            extra_resid = max(extra_resid, abs(float(cand[0]["mean_pct"]) - float(r["mean_pct"])))
    chk.close("T11.extra_combined_vs_val_bins", extra_resid, 1e-12,
              "EXTRA combined_q01e_plus_ABG_binned_summary matches val_bins (including A/G 160k bins)",
              {"matched_rows": n_pair})
    chk.eq("T11.fig4_bins_no_20k_tsvit",
           any(("TSViT" in json.dumps({k: v for k, v in r.items() if k != "source_file"}, ensure_ascii=False)) or
               ("20k" in json.dumps({k: v for k, v in r.items() if k != "source_file"}, ensure_ascii=False)) for r in bins_out),
           False, "Fig4d bins table contains no TSViT/20k rows (source path excluded)")

    # ---------- Fig 5 latency ----------
    lat = read_rows(H / "latency_160k.csv")
    chk.eq("T11.latency_rows", len(lat), 5, "H/latency_160k.csv has exactly 5 160K rows")
    lat_map = {
        "A (pure, legacy)": ("A", "Clear-Only", "A (pure, legacy)"),
        "CAC* (pure, legacy)": ("CAC", "CAC", "CAC* (pure, legacy)"),
        "Oracle-R + A (legacy)": ("Oracle-R+A", "Oracle-Median", "Oracle-R + A (legacy)"),
        "OCM-R + A (E10)": ("OCM-R+A", "OCM-R+A", "OCM-R + A (E10)"),
        "OCM-R + CAC* (E11)": ("OCM-R+CAC", "OCM-R+CAC", "OCM-R + CAC* (E11)"),
    }
    assert set(r["method"] for r in lat) == set(lat_map.keys()), set(r["method"] for r in lat)
    lat_out = []
    lat_resid = 0.0
    for r in lat:
        mid, disp, _src = lat_map[r["method"]]
        # cross-check F_cloud against val_summary 160k row
        vr = vs[r["method"]]
        lat_resid = max(lat_resid, abs(float(r["F_cloud_pct"]) - float(vr["F_cloud_mean_pct"])))
        lat_out.append({
            "model_id": mid, "display_name": disp, "source_method": r["method"],
            "split_scope": "val_19661_diagnostic", "F_cloud_pct": float(r["F_cloud_pct"]),
            "params_m": float(r["params_m"]),
            "latency_batch1_p50_ms": float(r["latency_batch1_p50_ms"]),
            "latency_batch1_p95_ms": float(r["latency_batch1_p95_ms"]),
            "forward_calls_per_tile": int(r["forward_calls_per_tile"]),
        })
    fields_lat = ["model_id", "display_name", "source_method", "split_scope", "F_cloud_pct",
                  "params_m", "latency_batch1_p50_ms", "latency_batch1_p95_ms", "forward_calls_per_tile"]
    write_table("p01_fig5_latency_160k.csv", fields_lat, lat_out)
    chk.close("T11.fig5_latency_Fcloud_vs_val_summary", lat_resid, 1e-9,
              "latency_160k F_cloud_pct equals val_summary 160k values (validation diagnostic)")
    chk.eq("T11.fig5_latency_no_tsvit_20k",
           any(("TSViT" in json.dumps(r, ensure_ascii=False)) or ("20k" in json.dumps(r, ensure_ascii=False)) for r in lat_out),
           False, "Fig5 latency table contains no TSViT/20k rows")
    chk.eq("T11.fig5_latency_only_5_160k_models",
           [r["model_id"] for r in lat_out], ["A", "CAC", "Oracle-R+A", "OCM-R+A", "OCM-R+CAC"],
           "Fig5 latency table contains only the five 160K models")

    # info for receipt
    chk.info("files", {
        "p01_test20148_160k_by_seed.csv": len(by_seed_out),
        "p01_test20148_160k_summary.csv": len(summary_out),
        "p01_val19661_160k_controls.csv": len(controls_out),
        "p01_fig4_curves_160k.csv": len(fig_rows),
        "p01_fig4_grid_160k.csv": len(grid_out),
        "p01_fig4_bins_160k.csv": len(bins_out),
        "p01_fig5_latency_160k.csv": len(lat_out),
    })
    chk.info("byseed_max_residual_pp", max_byseed_resid)
    chk.info("aggregate_max_residual_pp", max_agg_resid)
    chk.info("val_controls_doc_rounding_max", max_doc_resid)
    chk.info("fig4_curves_raw_max_diff", max_raw_resid)
    chk.info("fig4_bins_recalc_max_diff", max_bins_resid)
    chk.finish("p01_checks.json")


if __name__ == "__main__":
    main()
