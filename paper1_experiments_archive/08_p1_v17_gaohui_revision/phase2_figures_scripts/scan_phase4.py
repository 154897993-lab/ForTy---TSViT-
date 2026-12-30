#!/usr/bin/env python3
"""Phase-4 automated acceptance scan for the backfilled manuscript.

Checks:
  1. MiKTeX final log: zero errors, zero undefined refs/citations, zero overfull boxes.
  2. All paper TeX sources and the rendered PDF: zero forbidden internal/placeholder tokens.
  3. Abstract <= 250 words; exactly five Highlights each <= 85 characters.
  4. Table 5, Figure 6, Table S6 and Table S7 numeric cells present in the PDF and
     matching the audited source CSVs at the displayed precision (< 0.01 pp).
  5. New figure exists, old fig06_real_cloud.pdf remains in place, and figure numbering
     shifts from Fig. 6 to Fig. 7 correctly.
  6. No temporary preview/test files remain in the figures/scripts workspace.
Writes scan_phase4_result.json and exits non-zero on any hard failure.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PAPER = Path(r"D:/zzzzz/Chong/第二周/docs/paper")
WORK = Path(r"D:/zzzzz/Chong/第二周/项目工作区/p1_v17_revision/experiments")
SCRIPTS = WORK / "phase2_figures_scripts"
SUMMARY = WORK / "p012_stageB_3200/summary"
PDFTEXT = r"D:/MiKTeX/miktex/bin/x64/pdftotext.exe"
PDF = PAPER / "main.pdf"
LOG = PAPER / "main.log"


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_row(rows, **kw):
    for r in rows:
        if all(r.get(k) == str(v) for k, v in kw.items()):
            return r
    raise KeyError(kw)


def compact(text: str) -> str:
    t = text.replace("−", "-").replace("–", "-").replace("\u2212", "-").replace("\u00a0", " ")
    return re.sub(r"\s+", "", t)


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def scan_patterns(text: str):
    patterns = {
        "P0-12": (r"P0-12", re.I),
        "P0_code": (r"P0-\d+", re.I),
        "INTERFACE_tag": (r"INTERFACE", re.I),
        "SLOT_upper": (r"SLOT", 0),
        "pending_execution": (r"pending\s+execution", re.I),
        "not_yet_executed": (r"not\s+yet\s+executed", re.I),
        "test_20148": (r"test_20148", re.I),
        "val_19661": (r"val_19661", re.I),
        "CACstar": (r"CACstar", re.I),
        "E05": (r"(?<![A-Za-z0-9])E05(?![A-Za-z0-9])", re.I),
        "p09_": (r"p09_", re.I),
        "pixel_2x2_derived": (r"pixel_2x2_derived", re.I),
        "csv_filename": (r"[A-Za-z0-9_\-]+\.csv", re.I),
        "internal_path": (r"docs[/\\]final|项目工作区|p012_|p1_v17|b3200|Stage\s+B-3200", re.I),
        "source_csv_comment": (r"Source\s+CSVs?", re.I),
        "placeholder_phrase": (r"placeholder table|No simulated or guessed values|pending run", re.I),
    }
    hits = {}
    for name, (pat, flags) in patterns.items():
        ms = [m.group(0) for m in re.finditer(pat, text, flags)]
        if ms:
            hits[name] = ms[:5]
    return hits


def abstract_words(front_text: str) -> int:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front_text, re.S)
    a = m.group(1) if m else ""
    a = re.sub(r"(?<!\\)%.*", "", a)
    a = a.replace("\\%", "%").replace("\\ ", " ")
    a = re.sub(r"\$[^$]*\$", "0", a)
    a = re.sub(r"\\[a-zA-Z]+\{[^{}]*\}", "0", a)
    a = re.sub(r"[{}$~]", " ", a)
    return len([w for w in a.split() if re.search(r"[A-Za-z0-9]", w)])


def main():
    out = {}
    failures = []

    # 1. compile log
    log = LOG.read_text(encoding="utf-8", errors="ignore")
    errors = [ln for ln in log.splitlines() if ln.startswith("!")]
    undef = [ln for ln in log.splitlines() if re.search(r"(Reference|Citation).*undefined|There were undefined", ln)]
    overfull = [ln for ln in log.splitlines() if ln.startswith("Overfull")]
    underfull = [ln for ln in log.splitlines() if ln.startswith("Underfull")]
    output_m = re.search(r"Output written on main\.pdf \((\d+) pages, (\d+) bytes\)", log)
    out["compile"] = {
        "errors": len(errors), "undefined_refs_or_cites": len(undef),
        "overfull": len(overfull), "underfull": len(underfull),
        "pages": int(output_m.group(1)) if output_m else None,
        "pdf_bytes": int(output_m.group(2)) if output_m else None,
    }
    if errors or undef or overfull or not output_m:
        failures.append("compile_log")
    if underfull:
        # record but do not fail on benign underfull boxes
        out["compile_underfull_sample"] = underfull[:3]

    # 2. TeX sources and PDF forbidden-token scan
    tex_files = sorted([PAPER / "main.tex"] + list((PAPER / "sections").glob("*.tex")) +
                       [PAPER / "author_information_template.tex"])
    tex_hits = {}
    for p in tex_files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        h = scan_patterns(text)
        if h:
            tex_hits[str(p.relative_to(PAPER))] = h
    out["tex_scan"] = {"files": len(tex_files), "hits": tex_hits,
                       "hit_total": sum(len(v) for h in tex_hits.values() for v in h.values())}
    if tex_hits:
        failures.append("tex_banned_tokens")

    pdf_text = subprocess.run([PDFTEXT, "-layout", str(PDF), "-"], capture_output=True,
                              text=True, encoding="utf-8", errors="ignore").stdout
    pdf_hits = scan_patterns(pdf_text)
    out["pdf_scan"] = {"hits": pdf_hits, "question_marks": len(re.findall(r"\?\?", pdf_text)),
                       "chars": len(pdf_text)}
    if pdf_hits or re.search(r"\?\?", pdf_text):
        failures.append("pdf_banned_tokens")
    main_cut = pdf_text.find("Supplementary material")
    main_pdf_text = pdf_text[:main_cut] if main_cut > 0 else pdf_text
    raw_pat = r"all(?:\\?_)S(?:\\?_)|fixed(?:\\?_)S(?:\\?_)|all(?:\\?_)3200|Macro3"
    raw_main_hits = re.findall(raw_pat, main_pdf_text)
    out["main_body_raw_field_names"] = {"count": len(raw_main_hits), "hits": raw_main_hits[:10],
                                        "scope": "PDF text before Supplementary material"}
    if raw_main_hits:
        failures.append("main_body_raw_field_names")

    # 3. abstract and highlights
    front = (PAPER / "sections/front.tex").read_text(encoding="utf-8")
    aw = abstract_words(front)
    hi_text = (PAPER / "sections/highlights.tex").read_text(encoding="utf-8")
    items = []
    for ln in hi_text.splitlines():
        mm = re.match(r"\s*\\item\s+(.*)", ln)
        if mm:
            s = mm.group(1).replace("\\%", "%").replace("--", "–").strip()
            items.append({"text": s, "chars": len(s), "ok": len(s) <= 85})
    abstract_raw = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front, re.S)
    abstract_src = abstract_raw.group(1) if abstract_raw else ""
    out["abstract_words"] = aw
    out["abstract_ok"] = aw <= 250
    out["abstract_14_49_ok"] = ("14.90 and 14.49 pp design-weighted" in abstract_src and
                               "14.50 pp design-weighted" not in abstract_src)
    out["highlights"] = items
    out["highlights_ok"] = len(items) == 5 and all(x["ok"] for x in items)
    if not out["abstract_ok"] or not out["highlights_ok"] or not out["abstract_14_49_ok"]:
        failures.append("abstract_or_highlights")

    # region helper
    def region(start, end):
        i = pdf_text.find(start)
        j = pdf_text.find(end, i + len(start)) if end else len(pdf_text)
        if i < 0 or (end and j < 0):
            return ""
        return pdf_text[i:j]

    # 4a. Table 5 checks
    prim = read_csv(SUMMARY / "table_primary_2020_only.csv")
    t5_text = region("Table 5. Same-scene", "Fig. 6. Same-scene")
    t5c = compact(t5_text)
    t5_missing = []
    t5_vals = []
    t5_checks = 0
    domains = ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud", "fixed_S_cloud"]
    methods = ["Clear-Only", "DualSup", "CAC", "Oracle-Median"]
    for dom in domains:
        for w in ["design_weighted", "unweighted"]:
            for m in methods:
                r = get_row(prim, row_type="metric", arm="S", domain=dom, cloud_bin="all",
                            method_or_contrast=m, weighting=w)
                mean, sd = float(r["macro3_f1_mean_pct"]), float(r["macro3_f1_sd_pct"])
                exp = f"{mean:.2f}±{sd:.2f}"
                t5_checks += 1
                t5_vals += [mean, sd]
                if exp not in t5c:
                    t5_missing.append(("a", dom, w, m, exp))
    for b in ["5_20", "20_50", "50_100"]:
        for w in ["design_weighted", "unweighted"]:
            for m in methods:
                r = get_row(prim, row_type="metric", arm="S", domain="all_S_cloud", cloud_bin=b,
                            method_or_contrast=m, weighting=w)
                mean, sd = float(r["macro3_f1_mean_pct"]), float(r["macro3_f1_sd_pct"])
                exp = f"{mean:.2f}±{sd:.2f}"
                t5_checks += 1
                t5_vals += [mean, sd]
                if exp not in t5c:
                    t5_missing.append(("a_bin", b, w, m, exp))
    contrasts = ["DualSup-Clear-Only", "CAC-Clear-Only", "CAC-DualSup", "DualSup-Oracle-Median"]
    for w in ["design_weighted", "unweighted"]:
        for c in contrasts:
            for dom in domains[:4]:
                r = get_row(prim, row_type="contrast", arm="S", domain=dom, cloud_bin="all",
                            method_or_contrast=c, weighting=w)
                p = float(r["point_diff_pp"])
                if w == "design_weighted":
                    lo, hi = float(r["design_95_low_pp"]), float(r["design_95_high_pp"])
                else:
                    lo, hi = float(r["block_bootstrap95_low_pp"]), float(r["block_bootstrap95_high_pp"])
                exp = f"{p:+.2f}[{lo:+.2f},{hi:+.2f}]"
                t5_checks += 1
                t5_vals += [p, lo, hi]
                if exp not in t5c:
                    t5_missing.append(("b", w, c, dom, exp))
    t5_max_round = max(abs(v - round(v, 2)) for v in t5_vals)
    results_tex = (PAPER / "sections/results.tex").read_text(encoding="utf-8")
    raw_results_tokens = [r"all\_S", "all_S", r"fixed\_S", "fixed_S", r"all\_3200", "all_3200", "Macro3"]
    results_raw_hits = [t for t in raw_results_tokens if t in results_tex]
    required_clean = ["Whole cloudy scene", "SCL cloud+shadow", "Clear in cloudy",
                      "OCM cloud+shadow", "Paired cloud+shadow", "full 3,200 sample",
                      "three-class forest macro-F1"]
    clean_missing = [t for t in required_clean if t not in results_tex]
    footnote_defs = all(x in results_tex for x in [
        "Domain definitions: Whole cloudy scene = valid ten-band and SCL scene support",
        "SCL cloud+shadow = SCL cloud/shadow support within that scene",
        "Clear in cloudy = pixels clear in both original and replacement scenes",
        "OCM cloud+shadow = OmniCloudMask cloud/shadow support",
        "Paired cloud+shadow = SCL cloud+shadow restricted to C-arm-valid paired support"])
    out["table5"] = {"checks": t5_checks, "missing": t5_missing,
                     "max_display_rounding_pp": round(t5_max_round, 6),
                     "present": not t5_missing and t5_checks == 40 + 24 + 32,
                     "results_raw_field_names": results_raw_hits,
                     "clean_names_missing": clean_missing,
                     "footnote_definitions_ok": footnote_defs}
    if (t5_missing or t5_checks != 96 or t5_max_round >= 0.01 or results_raw_hits or
            clean_missing or not footnote_defs):
        failures.append("table5_values")

    # 4b. new figure and numbering
    fig_new = PAPER / "figures/fig06_forty_real_cloud_3200.pdf"
    fig_old = PAPER / "figures/fig06_real_cloud.pdf"
    fig_text = subprocess.run([PDFTEXT, "-layout", str(fig_new), "-"], capture_output=True,
                              text=True, encoding="utf-8", errors="ignore").stdout
    results_tex = (PAPER / "sections/results.tex").read_text(encoding="utf-8")
    fig_checks = {
        "new_exists": fig_new.exists() and fig_new.stat().st_size > 10000,
        "old_in_place": fig_old.exists() and fig_old.stat().st_size > 10000,
        "new_included": "figures/fig06_forty_real_cloud_3200.pdf" in results_tex,
        "old_still_included": "figures/fig06_real_cloud.pdf" in results_tex,
        "new_label": "fig:forty_real_cloud" in results_tex,
        "annotation_14_90": "+14.90 pp" in fig_text,
        "annotation_15_46": "+15.46 pp" in fig_text,
        "planted_weakest": "Planted weakest" in fig_text,
        "pdf_fig6_caption": "Fig. 6. Same-scene real-cloud ForTy" in pdf_text,
        "pdf_old_fig7_caption": "Fig. 7. Cross-region frozen transfer" in pdf_text,
        "c_axis_c_minus_s": "C - S / method-difference contrast (pp)" in fig_text,
        "no_old_s_minus_c_axis": ("S − C / method-difference contrast" not in fig_text and
                                  "S - C / method-difference contrast" not in fig_text),
        "canonical_G_labels": all(x in fig_text for x in ["G: Clear-Only", "G: Oracle", "G: DualSup", "G: CAC"]),
        "canonical_D_labels": all(x in fig_text for x in ["D: Oracle - Clear", "D: DualSup - Clear",
                                                           "D: CAC - Clear", "D: CAC - DualSup", "D: DualSup - Oracle"]),
        "no_internal_A_labels": not any(x in fig_text for x in ["G: A", "G: A+R", "D: A+R", "D: DualSup − A", "D: CAC − A"]),
        "no_raw_underscore_names": not any(x in fig_text for x in ["all_S_cloud", "all_3200", "fixed_S_cloud"]),
        "panel_b_clean_title": ("Cloud-cover decay in SCL cloud+shadow" in fig_text and
                                "Forest-class F1 under SCL cloud+shadow" in fig_text),
        "panel_c_clean_title": "S/C geometry sensitivity, full 3,200 sample" in fig_text,
        "legend_clean_labels": all(x in fig_text for x in ["Whole scene (common)", "Cloud+shadow (fixed S)", "±0.5 pp tolerance"]),
    }
    out["figure6"] = fig_checks
    if not all(fig_checks.values()):
        failures.append("figure6")

    # 4c. Table S6 checks
    s6_text = region("Table S6. Same-scene", "Table S7. Full eight")
    s6c = compact(s6_text)
    s6_missing = []
    s6_checks = 0
    man = read_csv(SUMMARY.parent / "b3200_manifest.csv")
    strata_order = ["N_00_15", "N_15_30", "N_30_45", "N_45_60", "N_60_75", "N_75_90", "S_00_15", "S_15_30", "S_30_45", "S_45_60"]
    for st in strata_order:
        rs = [r for r in man if r["stratum"] == st]
        n_h, N_h, w = len(rs), int(rs[0]["N_h"]), float(rs[0]["design_weight"])
        for exp in [str(N_h), str(n_h), f"{w:.4f}"]:
            s6_checks += 1
            if exp not in s6c:
                s6_missing.append(("stratum", st, exp))
    funnel = read_csv(SUMMARY / "table_coverage_funnel_12800.csv")
    fmap = {(r["section"], r["key"], r["subkey"]): r for r in funnel}

    def fu(sec, key, sub):
        return int(fmap[(sec, key, sub)]["count_unweighted"])

    def fw(sec, key, sub):
        return int(round(float(fmap[(sec, key, sub)]["count_design_weighted"])))

    cov_expected = [
        f"{fu('coverage','status','selected'):,}/{fu('coverage','status','no_candidate'):,}/{fu('coverage','status','error'):,}",
        f"{fu('coverage','year','2020'):,}/{fu('coverage','year','2019'):,}/{fu('coverage','year','2021'):,}",
        f"{fu('coverage','arm_slots','S_arm_slot'):,}/{fu('coverage','arm_slots','C_arm_slot'):,}",
        f"{fu('coverage','calibration_status','calibrated'):,}/{fu('coverage','calibration_status','missing_calibration'):,}",
    ]
    for exp in cov_expected:
        s6_checks += 1
        if exp not in s6c:
            s6_missing.append(("coverage", exp))
    for dom in ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"]:
        r = fmap[("pixel_support_domain", dom, "all")]
        for exp in [f"{int(r['count_unweighted']):,}", f"{int(round(float(r['count_design_weighted']))):,}"]:
            s6_checks += 1
            if exp not in s6c:
                s6_missing.append(("pixel", dom, exp))
    for key, pairs in [("slot_2x2_scl_ge5_x_ocm_pos", [("scl_ge5_1", "ocm_pos_0"), ("scl_ge5_1", "ocm_pos_1")]),
                       ("slot_2x2_scl_ge5_x_ocm_ge5", [("scl_ge5_1", "ocm_ge5_0"), ("scl_ge5_1", "ocm_ge5_1")])]:
        for k1, k2 in pairs:
            u, w = fu(key, k1, k2), fw(key, k1, k2)
            exp = f"{u:,}({w:,})"
            s6_checks += 1
            if exp not in s6c:
                s6_missing.append(("slot2x2", key, exp))
    # primary and fallback/combined means from CSV
    srcs = [("primary", read_csv(SUMMARY / "table_primary_2020_only.csv"), True),
            ("fallback", read_csv(SUMMARY / "table_fallback_2019_2021.csv"), False),
            ("combined", read_csv(SUMMARY / "table_combined_all_years.csv"), False)]
    for tag, src, has_sd in srcs:
        for m in methods:
            for w in ["design_weighted", "unweighted"]:
                r = get_row(src, row_type="metric", arm="S", domain="all_S_cloud",
                            cloud_bin="all", method_or_contrast=m, weighting=w)
                if has_sd:
                    for c in [1, 2, 3]:
                        for mt in ["P", "R", "F1"]:
                            exp = f"{float(r[f'class{c}_{mt}_mean_pct']):.2f}±{float(r[f'class{c}_{mt}_sd_pct']):.2f}"
                            s6_checks += 1
                            if exp not in s6c:
                                s6_missing.append(("primary_class", m, w, c, mt, exp))
                else:
                    exp = f"{float(r['macro3_f1_mean_pct']):.2f}"
                    s6_checks += 1
                    if exp not in s6c:
                        s6_missing.append((tag, m, w, "macro", exp))
    # sparse-bin Macro3 NA (three dashes in the sparse-bin Macro3 row; no numeric value)
    supp = (PAPER / "sections/supplement.tex").read_text(encoding="utf-8")
    sparse_line = re.search(r"Macro3 DW / UW[^\n]*", supp)
    sparse_ok = bool(sparse_line and sparse_line.group(0).count(r"\texttt{---}") == 3 and not re.search(r"& \d", sparse_line.group(0)))
    out["s6_sparse_bins_na"] = sparse_ok
    if not sparse_ok:
        s6_missing.append(("sparse_bins_na",))

    # geometry all 36 rows
    geom = read_csv(SUMMARY / "table_geometry_sensitivity_SC.csv")
    geo_max_round = 0.0
    geo_checked = 0
    for g in geom:
        sample = "A" if g["sample"] == "all_3200" else "E"
        dom = "fixed" if g["domain"] == "fixed_S_cloud" else "common"
        vals = [float(g["value_pp"]), float(g["simultaneous95_low_pp"]), float(g["simultaneous95_high_pp"]), float(g["radius_pp"])]
        geo_max_round = max(geo_max_round, max(abs(v - round(v, 4)) for v in vals))
        sig = (f"{sample}/{dom}{g['term']}{int(g['n_slots'])}"
               f"{float(g['value_pp']):+.4f}[{float(g['simultaneous95_low_pp']):+.4f},{float(g['simultaneous95_high_pp']):+.4f}]"
               f"{float(g['radius_pp']):.4f}Yes±{float(g['tolerance_pp']):.1f}")
        s6_checks += 1
        geo_checked += 1
        if sig not in s6c:
            s6_missing.append(("geometry", sample, dom, g["term"], sig))
    # crossyear six rows
    cy = read_csv(SUMMARY / "table_crossyear_sanity.csv")
    cy_checked = 0
    for y in ["2020", "2019", "2021"]:
        for arm in ["S", "C"]:
            rs = [r for r in cy if r["year"] == y and r["arm"] == arm]
            if not rs:
                continue
            def rng(key):
                vals = [float(r[key]) for r in rs]
                return f"[{min(vals):.4f},{max(vals):.4f}]"
            sig = (f"{y}{arm}{int(rs[0]['n_slots']):,}{int(rs[0]['n_clear_pixels']):,}"
                   f"{rng('mae_unweighted')}{rng('bias_unweighted')}{rng('mae_design_weighted')}{rng('bias_design_weighted')}")
            s6_checks += 1
            cy_checked += 1
            if sig not in s6c:
                s6_missing.append(("crossyear", y, arm, sig))
    out["tableS6"] = {"checks": s6_checks, "geometry_rows": geo_checked, "crossyear_rows": cy_checked,
                      "geometry_max_rounding": round(geo_max_round, 6),
                      "missing_count": len(s6_missing), "missing_sample": s6_missing[:10],
                      "sparse_bins_na": sparse_ok}
    if s6_missing or geo_checked != 36 or cy_checked != 6:
        failures.append("tableS6_values")

    # 4d. Table S7 checks (all 240 cells)
    conf_path = WORK / "phase1_offline_recalc/tables/p03_test20148_confusion_long.csv"
    conf = read_csv(conf_path)
    mods = [("A", "Clear-Only"), ("A+R", "Oracle-Median"), ("G", "Random-Erase"), ("DualSup", "DualSup"), ("CAC", "CAC")]
    seeds = ["20261113", "20261114", "20261115"]
    cm = defaultdict(lambda: [[0] * 8 for _ in range(8)])
    for r in conf:
        m, sc, cs, sd = r["model"], r["scene"], r["cloud_seed"], r["train_seed"]
        if m not in [x[0] for x in mods] or (m == "A+R" and sc == "SCG"):
            continue
        cm[(m, sd, sc, cs)][int(r["truth_id"]) - 1][int(r["pred_id"]) - 1] += int(r["n"])

    def metrics(mat):
        t = [mat[i][i] for i in range(8)]
        u = [sum(mat[i]) for i in range(8)]
        pr = [sum(mat[j][i] for j in range(8)) for i in range(8)]
        P = [100.0 * t[i] / pr[i] if pr[i] else float("nan") for i in range(8)]
        R = [100.0 * t[i] / u[i] if u[i] else float("nan") for i in range(8)]
        F = [100.0 * 2 * t[i] / (u[i] + pr[i]) if (u[i] + pr[i]) else 0.0 for i in range(8)]
        return P, R, F

    s7_vals = {}
    for m, name in mods:
        for mode in ["clear", "cloud"]:
            vals = [[[] for _ in range(8)] for _ in range(3)]
            for sd in seeds:
                if mode == "clear":
                    mats = [cm[(m, sd, "S0", "NA")]]
                else:
                    mats = [cm[(m, sd, sc, cs)] for sc in ["S1", "S2", "S3"] for cs in ["20261201", "20261202", "20261203"]]
                per = [metrics(x) for x in mats]
                for k in range(3):
                    for c in range(8):
                        vals[k][c].append(sum(x[k][c] for x in per) / len(per))
            for k, kn in enumerate("PRF"):
                for c in range(8):
                    a = vals[k][c]
                    s7_vals[(m, mode, c, kn)] = (sum(a) / 3.0, statistics.stdev(a))
    s7_text = region("Table S7. Full eight", None)
    s7c = compact(s7_text)
    s7_missing = []
    s7_checks = 0
    s7_round = 0.0
    for m, name in mods:
        for mode in ["clear", "cloud"]:
            for c in range(8):
                for kn in ["P", "R", "F"]:
                    mean, sd = s7_vals[(m, mode, c, kn)]
                    exp = f"{mean:.2f}±{sd:.2f}"
                    s7_checks += 1
                    s7_round = max(s7_round, abs(mean - round(mean, 2)), abs(sd - round(sd, 2)))
                    if exp not in s7c:
                        s7_missing.append((name, mode, c, kn, exp))
    for nm in ["Natural", "Planted", "Tree crops", "Other vegetation", "Built areas", "Water", "Ice", "Bare ground"]:
        s7_checks += 1
        if compact(nm) not in s7c:
            s7_missing.append(("classname", nm))
    out["tableS7"] = {"checks": s7_checks, "missing_count": len(s7_missing),
                      "missing_sample": s7_missing[:10],
                      "max_display_rounding": round(s7_round, 6)}
    if s7_missing or s7_checks != 240 + 8 or s7_round >= 0.01:
        failures.append("tableS7_values")

    # 4e. typesetting refinement checks (line numbers removed; bold/underline table highlights)
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    supp_tex = (PAPER / "sections/supplement.tex").read_text(encoding="utf-8")
    ref = {
        "lineno_removed": ("lineno" not in main_tex and "\\linenumbers" not in main_tex),
        "results_bold_cells": results_tex.count(r"\mathbf{"),
        "results_underline_cells": results_tex.count(r"\underline{"),
        "results_plain_bold_cells": results_tex.count(r"\textbf{"),
        "supplement_bold_cells": supp_tex.count(r"\mathbf{") + supp_tex.count(r"\textbf{"),
        "results_bold_rule_notes": results_tex.lower().count("bold marks"),
        "supplement_bold_rule_notes": supp_tex.lower().count("bold marks"),
        "table5_underline_rule_note": "underline marks the best mask-free method (excluding oracle-median)" in results_tex.lower(),
    }
    ref_ok = (ref["lineno_removed"] and ref["results_bold_cells"] > 0 and
              ref["results_underline_cells"] == 16 and ref["supplement_bold_cells"] > 0 and
              ref["results_bold_rule_notes"] == 6 and ref["supplement_bold_rule_notes"] >= 4 and
              ref["table5_underline_rule_note"])
    ref["ok"] = ref_ok
    out["typesetting_refinement"] = ref
    if not ref_ok:
        failures.append("typesetting_refinement")

    # 5. cleanup check
    leftovers = []
    for p in SCRIPTS.iterdir():
        if p.name.startswith("_preview") or p.name.startswith("_phase4_") or p.suffix in {".png", ".tmp"}:
            leftovers.append(p.name)
    out["leftover_temp_files"] = leftovers
    if leftovers:
        failures.append("leftover_temp_files")

    out["failures"] = failures
    out["PASS"] = len(failures) == 0
    result_path = SCRIPTS / "scan_phase4_result.json"
    result_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=True, indent=2))
    return 0 if out["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
