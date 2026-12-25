#!/usr/bin/env python3
"""Local aggregation for EXTRA_20261219 task 1 (A/CAC*/G cloud bins) and
task 2b (G13 n=3 validation table).  Pure CPU, reads synced artifacts only."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

EXTRA = Path(__file__).resolve().parent.parent
ROOT = EXTRA.parent
STEP = ROOT.parent
WEEK = STEP.parent.parent
Q01E = ROOT / "Q01e"
BINS = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]

MODELS = [
    ("A13", "A1", "A (pure, legacy)", "Legacy_A13", "160k", 20261113),
    ("A14", "A1", "A (pure, legacy)", "Legacy_A14", "160k", 20261114),
    ("A15", "A1", "A (pure, legacy)", "Legacy_A15", "160k", 20261115),
    ("CACstar13", "A1", "CAC* (pure, legacy)", "Legacy_CACstar13", "160k", 20261113),
    ("CACstar14", "A1", "CAC* (pure, legacy)", "Legacy_CACstar14", "160k", 20261114),
    ("CACstar15", "A1", "CAC* (pure, legacy)", "Legacy_CACstar15", "160k", 20261115),
    ("G13", "A1", "G (legacy)", "Legacy_G13", "160k", 20261113),
    ("G14", "A1", "G (legacy)", "Legacy_G14", "160k", 20261114),
    ("G15", "A1", "G (legacy)", "Legacy_G15", "160k", 20261115),
]


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def mean_sd(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None, None
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return m, sd


def build_bins():
    seed_rows = []
    for name, block, method, method_id, budget, seed in MODELS:
        p = EXTRA / "eval" / name / "cloud_mask_binned_metrics.json"
        if not p.is_file():
            raise FileNotFoundError(p)
        j = jload(p)
        if j.get("split") != "validation" or j.get("official_test_accessed") is not False:
            raise ValueError(f"compliance failure {p}")
        B = j["bins"]
        for bn in BINS:
            b = B[bn]
            f1 = b.get("f1", {})
            iou = b.get("iou", {})
            for metric, val in (
                ("forest_macro_f1", b.get("forest_macro_f1")),
                ("miou", b.get("miou")),
                ("planted_f1", f1.get("planted")),
                ("planted_iou", iou.get("planted")),
            ):
                seed_rows.append({
                    "block": block, "method": method, "method_id": method_id,
                    "budget": budget, "seed": seed, "bin": bn, "metric": metric,
                    "value_pct": float(val) * 100.0, "n_pixels": b.get("n_pixels"),
                })
    fields = ["block", "method", "method_id", "budget", "seed", "bin", "metric", "value_pct", "n_pixels"]
    with (EXTRA / "extra_binned_by_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(seed_rows)

    groups = defaultdict(list)
    for r in seed_rows:
        groups[(r["block"], r["method"], r["budget"], r["bin"], r["metric"])].append(r)
    summary_rows = []
    for (block, method, budget, bn, metric), rs in sorted(groups.items()):
        m, sd = mean_sd([r["value_pct"] for r in rs])
        summary_rows.append({
            "block": block, "method": method, "budget": budget, "n_seeds": len(rs),
            "seeds": ";".join(str(r["seed"]) for r in sorted(rs, key=lambda x: x["seed"])),
            "bin": bn, "metric": metric, "mean_pct": m, "sd_pct": sd,
        })
    sfields = ["block", "method", "budget", "n_seeds", "seeds", "bin", "metric", "mean_pct", "sd_pct"]
    with (EXTRA / "extra_binned_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        w.writerows(summary_rows)

    # Union with Q01e binned summary (Q01e lacks A/CAC*/G).
    qpath = Q01E / "q01e_binned_summary.csv"
    combined = []
    if qpath.is_file():
        with qpath.open(newline="", encoding="utf-8") as f:
            combined.extend(list(csv.DictReader(f)))
    combined.extend(summary_rows)
    with (EXTRA / "combined_q01e_plus_ABG_binned_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        w.writerows(combined)
    return seed_rows, summary_rows


def build_validation_g13():
    s = jload(EXTRA / "eval" / "G13" / "eval_summary.json")
    if s.get("split") != "validation" or s.get("official_test_accessed") is not False:
        raise ValueError("G13 compliance failure")
    h = s["headline"]
    planted = s["planted_f1_by_scene"]
    # Compare against archived ruan handoff full_results.json
    ruan = WEEK / "阮" / "第四批交付" / "给高辉_ForTy评测明细与PASTIS接力" / "评测回执" / "G13-restart" / "full_results.json"
    audit = {"our_headline": h, "our_planted": {"S0": planted.get("S0"), "F_cloud": planted.get("F_cloud"), "SCG": planted.get("SCG")},
             "checkpoint_sha256": s.get("checkpoint_sha256")}
    if ruan.is_file():
        rj = jload(ruan)
        audit["ruan_full_results"] = rj.get("scores")
        diffs = {}
        for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"):
            if k in rj.get("scores", {}):
                diffs[k] = float(h[k]) - float(rj["scores"][k])
        audit["ours_minus_ruan"] = diffs
    (EXTRA / "G13_validation_vs_ruan_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    by_path = Q01E / "q01e_block_abc_validation_by_seed.csv"
    rows = []
    fields = []
    if by_path.is_file():
        with by_path.open(newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            fields = rdr.fieldnames
            rows = list(rdr)
    # Remove any prior G13 row, append fresh from our eval.
    rows = [r for r in rows if not (r.get("method") == "G (legacy)" and str(r.get("seed")) == "20261113")]
    # Fill G14/G15 SCG (blank in Q01e CSV) from the archived G14/G15 handoff JSONs.
    handoff = STEP / "handoff"
    for seed, fn in (("20261114", "G14_handoff.json"), ("20261115", "G15_handoff.json")):
        hp = handoff / fn
        if hp.is_file():
            ev = jload(hp).get("evaluation", {})
            val = ev.get("scg_mean_f1") or ev.get("scg_mean_f1")
            for r in rows:
                if r.get("method") == "G (legacy)" and str(r.get("seed")) == seed and not r.get("SCG"):
                    r["SCG"] = repr(100.0 * float(val))
                    r["source"] = str(r.get("source", "")) + ";SCG_from_" + fn
    g13 = {
        "block": "A1", "method": "G (legacy)", "method_id": "Legacy_G13", "budget": "160k",
        "seed": "20261113", "kind": "extra_pure_infer",
        "S0": 100 * h["S0"], "S1": 100 * h["S1"], "S2": 100 * h["S2"], "S3": 100 * h["S3"],
        "F_cloud": 100 * h["F_cloud"], "SCG": 100 * h["SCG"],
        "planted_S0": 100 * planted["S0"], "planted_F_cloud": 100 * planted["F_cloud"],
        "planted_SCG": 100 * planted["SCG"],
        "checkpoint_sha256": s.get("checkpoint_sha256"),
        "source": "EXTRA_20261219/eval/G13/eval_summary.json",
        "split": "validation", "official_test_accessed": "False",
    }
    rows.append(g13)
    if fields:
        with (EXTRA / "validation_by_seed_with_G13.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    # G-only n=3 summary
    g_rows = [r for r in rows if r.get("method") == "G (legacy)"]
    out = []
    for r in sorted(g_rows, key=lambda x: x["seed"]):
        out.append({"model_id": r["method_id"], "seed": r["seed"],
                    "S0": float(r["S0"]), "S1": float(r["S1"]), "S2": float(r["S2"]),
                    "S3": float(r["S3"]), "F_cloud": float(r["F_cloud"]),
                    "SCG": float(r["SCG"]) if r.get("SCG") not in (None, "") else None,
                    "planted_F_cloud": float(r["planted_F_cloud"]) if r.get("planted_F_cloud") not in (None, "") else None,
                    "checkpoint_sha256": r.get("checkpoint_sha256")})
    with (EXTRA / "validation_G_n3_by_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    summary = {}
    for m in ("S0", "S1", "S2", "S3", "F_cloud", "planted_F_cloud"):
        vals = [x[m] for x in out if x.get(m) is not None]
        mn, sd = mean_sd(vals)
        summary[f"{m}_mean_pct"] = mn
        summary[f"{m}_sd_pct"] = sd
    summary["SCG_mean"] = None
    scg_vals = [x["SCG"] for x in out if x.get("SCG") is not None]
    if scg_vals:
        mn, sd = mean_sd(scg_vals)
        summary["SCG_mean_pct"], summary["SCG_sd_pct"] = mn, sd
    summary["n_seeds"] = len(out)
    summary["seeds"] = ";".join(x["seed"] for x in out)
    (EXTRA / "validation_G_n3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Updated full validation summary (only G row replaced with n=3)
    spath = Q01E / "q01e_block_abc_summary.csv"
    if spath.is_file():
        with spath.open(newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            sfields = rdr.fieldnames
            srows = list(rdr)
        for r in srows:
            if r.get("method") == "G (legacy)" and r.get("budget") == "160k":
                r["n_seeds"] = "3"
                r["seeds"] = "20261113;20261114;20261115"
                for m in ("S0", "S1", "S2", "S3", "F_cloud", "SCG", "planted_F_cloud"):
                    r[f"{m}_mean_pct"] = summary.get(f"{m}_mean_pct")
                    r[f"{m}_sd_pct"] = summary.get(f"{m}_sd_pct")
        with (EXTRA / "validation_summary_with_G_n3.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sfields)
            w.writeheader()
            w.writerows(srows)
    return g13, summary, audit, out


def main():
    seed_rows, summary_rows = build_bins()
    g13, gsum, audit, gout = build_validation_g13()
    print("BINS rows", len(seed_rows), "summary", len(summary_rows))
    print("G13 audit", json.dumps(audit.get("ours_minus_ruan", {}), ensure_ascii=False))
    print("G n3 summary", json.dumps(gsum, ensure_ascii=False))
    # compact console table for forest f1 new methods
    for method in ("A (pure, legacy)", "CAC* (pure, legacy)", "G (legacy)"):
        vals = {}
        for bn in BINS:
            r = next(x for x in summary_rows if x["method"] == method and x["bin"] == bn and x["metric"] == "forest_macro_f1")
            vals[bn] = (r["mean_pct"], r["sd_pct"])
        print(method, "forest_macro_f1 bins:", {k: (round(v[0], 3), None if v[1] is None else round(v[1], 3)) for k, v in vals.items()})


if __name__ == "__main__":
    main()
