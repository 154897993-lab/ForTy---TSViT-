#!/usr/bin/env python
"""Automated numerical, formatting, redline, and LaTeX audit for paper_v18_final."""
from __future__ import annotations

import csv
import json
import os
import re
import sys

ROOT = r"D:\zzzzz\Chong\第二周\项目工作区\p1_v17_revision"
PAPER = os.path.join(ROOT, "paper_v18_final")
EXP = os.path.join(ROOT, "experiments")
V17_ORIG = r"D:\zzzzz\Chong\第二周\docs\paper"

failures = []
checks = {}


def fail(msg):
    failures.append(msg)


def read_text(rel):
    with open(os.path.join(PAPER, rel), encoding="utf-8") as f:
        return f.read()


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def strip_tex(s):
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\underline\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("~", " ").replace("\\,", " ").replace("\\%", "%")
    s = s.replace("\\leq", "<=").replace("\\geq", ">=").replace("\\pm", "±")
    return s.strip()


# 1. Abstract word count <= 250
front = read_text("sections/front.tex")
m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front, re.S)
assert m_abs, "Abstract not found"
abs_clean = strip_tex(m_abs.group(1))
abs_clean = re.sub(r"---", " — ", abs_clean)
abs_words = [w for w in re.split(r"\s+", abs_clean.strip()) if w and w != "—"]
checks["abstract_word_count"] = len(abs_words)
if len(abs_words) > 250:
    fail(f"Abstract word count {len(abs_words)} > 250")

# 2. Highlights: 5 items, each <= 85 chars
hl = read_text("sections/highlights.tex")
hl_items = [strip_tex(x).strip() for x in re.findall(r"\\item\s+([^\n]+)", hl)]
checks["highlights_count"] = len(hl_items)
checks["highlights_lengths"] = [len(x) for x in hl_items]
if len(hl_items) != 5 or any(len(x) > 85 for x in hl_items):
    fail(f"Highlights invalid: count={len(hl_items)}, lens={checks['highlights_lengths']}")

# 3. Typesetting & redlines
main_tex = read_text("main.tex")
checks["lineno_removed"] = ("lineno" not in main_tex)
if not checks["lineno_removed"]:
    fail("lineno still present in main.tex")

main_files = ["sections/front.tex", "sections/highlights.tex", "sections/introduction.tex",
              "sections/related_work.tex", "sections/datasets.tex", "sections/methods.tex",
              "sections/results.tex", "sections/discussion.tex", "sections/declarations.tex"]
main_all = "\n".join(read_text(f) for f in main_files)
supp_tex = read_text("sections/supplement.tex")
full_all = main_all + "\n" + supp_tex

# DualSup intact
checks["dualsup_count"] = len(re.findall(r"\bDualSup\b", full_all))
if checks["dualsup_count"] < 30:
    fail(f"DualSup count suspiciously low: {checks['dualsup_count']}")

# Zero pixel_2x2_derived
if "pixel_2x2_derived" in full_all:
    fail("Found banned pixel_2x2_derived")

# Zero banned overclaiming words in main text (excluding harmless "first-stage" / "First," / "not ... superior")
banned_patterns = [
    (r"\bunique\b", "unique"),
    (r"\bnovel\b", "novel"),
    (r"\bsuperior\b", "superior"),
    (r"\bsuperiority\b", "superiority"),
    (r"稳定优越", "稳定优越"),
    (r"独特优于", "独特优于"),
    (r"\bval_19661\b", "val_19661"),
    (r"\ball_S_cloud\b", "all_S_cloud in main"),
    (r"\bfixed_S_cloud\b", "fixed_S_cloud in main"),
    (r"\ball_S_valid\b", "all_S_valid in main"),
    (r"\ball_S_ocm_cloud\b", "all_S_ocm_cloud in main"),
    (r"\bG_A\b|\bG_E05\b|\bD_CAC\b", "raw geometry key in main"),
    (r"DualSup-Matched checkpoint was absent", "stale missing E05 note"),
    (r"missing upstream|block-joint count table", "stale missing US CI note"),
    (r"single full-scale reference run", "stale Dual-BN n=1 note"),
]
hits_banned = {}
for pat, label in banned_patterns:
    # check main_all (for raw keys, check main_all only; for overclaiming words check main_all)
    m = re.findall(pat, main_all, re.I)
    if m:
        # Check if "unique" appears only in factual "unique sample identifiers" / "unique patch--season slots"
        if label == "unique":
            # allow factual "unique sample identifiers" and "unique patch--season slots"
            non_factual = [x for x in re.finditer(pat, main_all, re.I)
                           if not re.search(r"unique (sample identifiers|patch--season slots)", main_all[x.start():x.start()+40], re.I)]
            if non_factual:
                hits_banned[label] = len(non_factual)
                fail(f"Banned pattern '{label}' matched {len(non_factual)} non-factual times")
        else:
            hits_banned[label] = len(m)
            fail(f"Banned pattern '{label}' matched {len(m)} times in main text")
checks["banned_hits"] = hits_banned

# Check "first" is never a priority claim like "first study/work/method/framework"
first_claims = re.findall(r"\bthe first\b[^.\n]{0,40}", main_all, re.I)
first_bad = [c for c in first_claims if re.search(r"(study|work|paper|method|framework|to\s+evaluate|to\s+show|to\s+demonstrate)", c, re.I)]
if first_bad:
    fail(f"Priority 'first' claim found: {first_bad}")
checks["first_priority_claims"] = first_bad

# 4. Exact numerical verification against source CSVs
res_tex = read_text("sections/results.tex")

def parse_pm(cell):
    c = strip_tex(cell)
    m = re.match(r"^([+-]?\d+\.\d+)±(\d+\.\d+)$", c.replace(" ", ""))
    if m:
        return float(m.group(1)), float(m.group(2))
    return None

def parse_ci(cell):
    c = strip_tex(cell).replace(" ", "")
    m = re.match(r"^([+-]?\d+\.\d+)\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]$", c)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None

def check_close(ctx, got, exp, tol=0.011):
    if abs(got - exp) > tol:
        fail(f"NUM MISMATCH {ctx}: got={got}, exp={exp:.4f} (diff={abs(got-exp):.4f})")

# Load source summaries
t4_5b = read_csv(os.path.join(EXP, r"phase5b_test20148_full\summary\table4_test20148_summary.csv"))
t4_5c = read_csv(os.path.join(EXP, r"phase5c_e05_retrain\summary\e05_3seed_test20148_summary.csv"))
t4_5d = read_csv(os.path.join(EXP, r"phase5d_e01_dualbn\summary\phase5d_test20148_summary.csv"))
p5e_prim = read_csv(os.path.join(EXP, r"phase5e_stageB3200_e05_g\summary\table_primary_2020_only.csv"))
p5e_fb = read_csv(os.path.join(EXP, r"phase5e_stageB3200_e05_g\summary\table_fallback_2019_2021.csv"))
p5e_comb = read_csv(os.path.join(EXP, r"phase5e_stageB3200_e05_g\summary\table_combined_all_years.csv"))
p5e_geom = read_csv(os.path.join(EXP, r"phase5e_stageB3200_e05_g\summary\table_geometry_sensitivity_SC.csv"))
us_rerun = read_csv(os.path.join(EXP, "phase5_us_rerun.csv"))

# Build lookup for Table 2 & Table 4
src_t4 = {}
map_5b = {
    "Clear-Only": "Clear-Only",
    "Oracle-Median": "Oracle-Median",
    "Random-Erase": "Random-Erase",
    "DualSup": "DualSup",
    "CAC": "CAC",
    "OCM-Median + Clear-Only (E10)": "OCM-Median + Clear-Only",
    "OCM-Median + CAC (E11)": "OCM-Median + CAC",
    "BN-Recal (E13 BN-only)": "BN-Recal",
    "TENT-Episodic (E13 TENT-post)": "TENT-1step",
}
for r in t4_5b:
    if r["display_name"] in map_5b:
        src_t4[(map_5b[r["display_name"]], r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))
for r in t4_5c:
    src_t4[("DualSup-Matched", r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))
for r in t4_5d:
    if r["branch"] == "clean_bn":
        src_t4[("Dual-BN (clear branch)", r["metric"])] = (float(r["mean_pct"]), float(r["sd_pp"]))

# Verify Table 2
t2_blk = re.search(r"\\label\{tab:2\}.*?\\end\{tabular\*\}", res_tex, re.S).group(0)
t2_n = 0
for line in t2_blk.splitlines():
    if "&" in line and "±" in strip_tex(line):
        parts = [p.strip() for p in line.split("&")]
        meth = strip_tex(parts[0])
        cols = ["S0", "S1", "S2", "S3", "F_cloud", "SCG"]
        for ci, metric in enumerate(cols):
            cell = parts[4 + ci].replace("\\\\", "").strip()
            if strip_tex(cell) == "---":
                continue
            pm = parse_pm(cell)
            assert pm, f"Cannot parse T2 {meth} {metric}: {cell}"
            exp = src_t4[(meth, metric)]
            check_close(f"T2 {meth} {metric} mean", pm[0], exp[0])
            check_close(f"T2 {meth} {metric} sd", pm[1], exp[1])
            t2_n += 2
checks["table2_verified_values"] = t2_n

# Verify Table 4
t4_blk = re.search(r"\\label\{tab:4\}.*?\\end\{tabular\*\}", res_tex, re.S).group(0)
t4_n = 0
for line in t4_blk.splitlines():
    if "&" in line and "±" in strip_tex(line):
        parts = [p.strip() for p in line.split("&")]
        meth = strip_tex(parts[0])
        cols = ["S0", "F_cloud", "SCG", "M > 0.9"]
        for ci, metric in enumerate(cols):
            cell = parts[4 + ci].replace("\\\\", "").strip()
            if strip_tex(cell) == "---":
                continue
            pm = parse_pm(cell)
            assert pm, f"Cannot parse T4 {meth} {metric}: {cell}"
            exp = src_t4[(meth, metric)]
            check_close(f"T4 {meth} {metric} mean", pm[0], exp[0])
            check_close(f"T4 {meth} {metric} sd", pm[1], exp[1])
            t4_n += 2
checks["table4_verified_values"] = t4_n

# Verify Table 5a & 5b
p5e_m = {}
p5e_c = {}
for r in p5e_prim:
    if r["arm"] != "S":
        continue
    if r["row_type"] == "metric":
        p5e_m[(r["domain"], r["cloud_bin"], r["weighting"], r["method_or_contrast"])] = (
            float(r["macro3_f1_mean_pct"]), float(r["macro3_f1_sd_pct"])
        )
    elif r["row_type"] == "contrast":
        lo = float(r["design_95_low_pp"] if r["weighting"] == "design_weighted" else r["block_bootstrap95_low_pp"])
        hi = float(r["design_95_high_pp"] if r["weighting"] == "design_weighted" else r["block_bootstrap95_high_pp"])
        p5e_c[(r["domain"], r["cloud_bin"], r["weighting"], r["method_or_contrast"])] = (
            float(r["point_diff_pp"]), lo, hi
        )

t5a_blk = re.search(r"\\label\{tab:5\}.*?\\end\{tabular\*\}", res_tex, re.S).group(0)
t5a_n = 0
cur_w = "design_weighted"
row_map = {
    "Whole cloudy scene": ("all_S_valid", "all"),
    "SCL cloud+shadow": ("all_S_cloud", "all"),
    "Clear in cloudy": ("all_S_clear_in_cloudy", "all"),
    "OCM cloud+shadow": ("all_S_ocm_cloud", "all"),
    "Paired cloud+shadow": ("fixed_S_cloud", "all"),
    "SCL 5--20%": ("all_S_cloud", "5_20"),
    "SCL 20--50%": ("all_S_cloud", "20_50"),
    "SCL >=50%": ("all_S_cloud", "50_100"),
}
meth6 = ["Clear-Only", "Random-Erase", "DualSup", "DualSup-Matched", "CAC", "Oracle-Median"]
for line in t5a_blk.splitlines():
    if "Unweighted three-class" in line:
        cur_w = "unweighted"
    if "&" in line and "±" in strip_tex(line):
        parts = [p.strip() for p in line.split("&")]
        lbl = strip_tex(parts[0]).split("(")[0].strip()
        dom, cbin = row_map[lbl]
        for mi, meth in enumerate(meth6):
            cell = parts[1 + mi].replace("\\\\", "").strip()
            pm = parse_pm(cell)
            assert pm, f"Cannot parse T5a {cur_w} {lbl} {meth}: {cell}"
            exp = p5e_m[(dom, cbin, cur_w, meth)]
            check_close(f"T5a {cur_w} {lbl} {meth} mean", pm[0], exp[0])
            check_close(f"T5a {cur_w} {lbl} {meth} sd", pm[1], exp[1])
            t5a_n += 2
checks["table5a_verified_values"] = t5a_n

# Table 5b
t5b_blk = re.search(r"\\textit\{\(b\) Paired differences.*?\\end\{tabular\*\}", res_tex, re.S).group(0)
t5b_n = 0
cur_w = "design_weighted"
dom4 = ["all_S_valid", "all_S_cloud", "all_S_clear_in_cloudy", "all_S_ocm_cloud"]
for line in t5b_blk.splitlines():
    if "Unweighted: paired" in line:
        cur_w = "unweighted"
    if "&" in line and "[" in line and "\\toprule" not in line and "Paired differences" not in line:
        parts = [p.strip() for p in line.split("&")]
        cname = strip_tex(parts[0]).replace(" - ", "-")
        for di, dom in enumerate(dom4):
            cell = parts[1 + di].replace("\\\\", "").strip()
            ci = parse_ci(cell)
            assert ci, f"Cannot parse T5b {cur_w} {cname} {dom}: {cell}"
            exp = p5e_c[(dom, "all", cur_w, cname)]
            check_close(f"T5b {cur_w} {cname} {dom} pt", ci[0], exp[0])
            check_close(f"T5b {cur_w} {cname} {dom} lo", ci[1], exp[1])
            check_close(f"T5b {cur_w} {cname} {dom} hi", ci[2], exp[2])
            t5b_n += 3
checks["table5b_verified_values"] = t5b_n

# Verify Table 6b US CAC - DualSup CIs
t6_blk = re.search(r"\\label\{tab:6\}.*?\\end\{tabular\*\}", res_tex, re.S).group(0)
us_map = {}
for r in us_rerun:
    if r.get("reference") == "DualSup":
        us_map[(r["cohort"], r["view"])] = (float(r["mean"]), float(r["ci95_low"]), float(r["ci95_high"]))
t6_us_n = 0
for line in t6_blk.splitlines():
    if ("US 1,045: CAC" in line or "US 560: CAC" in line) and "DualSup" in line:
        parts = [p.strip() for p in line.split("&")]
        cohort = "US1045" if "1,045" in parts[0] else "US560"
        for idx, view in [(1, "Clear"), (2, "Cloudy scene"), (4, "Cloud pixels")]:
            cell = parts[idx].replace("\\\\", "").strip()
            ci = parse_ci(cell)
            assert ci, f"Cannot parse T6b {cohort} {view}: {cell}"
            exp = us_map[(cohort, view)]
            check_close(f"T6b {cohort} {view} pt", ci[0], exp[0])
            check_close(f"T6b {cohort} {view} lo", ci[1], exp[1])
            check_close(f"T6b {cohort} {view} hi", ci[2], exp[2])
            t6_us_n += 3
checks["table6b_us_cac_dualsup_verified_values"] = t6_us_n

# Verify Table S6c all 56 geometry rows
geom_map = {(r["sample"], r["domain"], r["term"]): (
    int(r["n_slots"]), float(r["value_pp"]), float(r["simultaneous95_low_pp"]),
    float(r["simultaneous95_high_pp"]), float(r["radius_pp"])
) for r in p5e_geom}
s6c_n = 0
for line in supp_tex.splitlines():
    if line.startswith(("A / common", "A / fixed", "E / common", "E / fixed")):
        parts = [p.strip() for p in line.split("&")]
        samp = "all_3200" if parts[0].startswith("A") else "exclude_dev"
        dom = "common" if "common" in parts[0] else "fixed_S_cloud"
        term = parts[1].replace("\\_", "_")
        slots = int(parts[2])
        val = float(strip_tex(parts[3]))
        ci_m = re.search(r"\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]", strip_tex(parts[4]))
        assert ci_m, f"Cannot parse S6c CI: {line}"
        lo, hi = float(ci_m.group(1)), float(ci_m.group(2))
        rad = float(strip_tex(parts[5]))
        exp = geom_map[(samp, dom, term)]
        if slots != exp[0]:
            fail(f"S6c slots mismatch {samp} {dom} {term}")
        check_close(f"S6c {samp} {dom} {term} val", val, exp[1], tol=0.00015)
        check_close(f"S6c {samp} {dom} {term} lo", lo, exp[2], tol=0.00015)
        check_close(f"S6c {samp} {dom} {term} hi", hi, exp[3], tol=0.00015)
        check_close(f"S6c {samp} {dom} {term} rad", rad, exp[4], tol=0.00015)
        s6c_n += 1
checks["tableS6c_geometry_rows_verified"] = s6c_n
if s6c_n != 56:
    fail(f"Expected 56 S6c geometry rows, found {s6c_n}")

# Verify sparse fallback bins Macro3 = ---
if not re.search(r"Macro3 DW / UW\}\s*&\s*\\multicolumn\{2\}\{c\}\{\\texttt\{---\}\}\s*&\s*\\multicolumn\{2\}\{c\}\{\\texttt\{---\}\}\s*&\s*\\multicolumn\{2\}\{c\}\{\\texttt\{---\}\}", supp_tex):
    fail("Sparse fallback Macro3 = --- missing in Table S6b")

# Verify Table S8 (Dual-BN clean/cloud + OCM thick-only sensitivity)
s8_blk = re.search(r"\\label\{tab:supp8\}.*?\\end\{tabular\*\}", supp_tex, re.S)
assert s8_blk, "Table S8 not found"
s8_text = s8_blk.group(0)
src_5d = {(r["branch"], r["metric"]): (float(r["mean_pct"]), float(r["sd_pp"])) for r in t4_5d if r["mean_pct"].strip() and r["sd_pp"].strip()}
src_ocm = {(r["display_name"], r["metric"]): (float(r["mean_pct"]), float(r["sd_pp"])) for r in t4_5b if r["mean_pct"].strip() and r["sd_pp"].strip()}
s8_n = 0
for line in s8_text.splitlines():
    if "&" not in line or "±" not in strip_tex(line):
        continue
    parts = [p.strip() for p in line.split("&")]
    lbl = strip_tex(parts[0])
    if lbl in ("Clean branch (primary)", "Cloud branch (sensitivity)"):
        br = "clean_bn" if lbl.startswith("Clean") else "cloud_bn"
        # distinguish top block (S0..SCG) vs bottom block (bins + planted + miou)
        first_pm = parse_pm(parts[1])
        if abs(first_pm[0] - src_5d[(br, "S0")][0]) < 0.05:
            cols = ["S0", "S1", "S2", "S3", "F_cloud", "SCG"]
        else:
            cols = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9", "planted_F_cloud", "miou_F_cloud"]
        for ci, met in enumerate(cols):
            pm = parse_pm(parts[1 + ci].replace("\\\\", "").strip())
            exp = src_5d[(br, met)]
            check_close(f"S8 {br} {met} mean", pm[0], exp[0])
            check_close(f"S8 {br} {met} sd", pm[1], exp[1])
            s8_n += 2
    elif lbl.startswith("OCM-Median"):
        ocm_key_map = {
            "OCM-Median + Clear-Only (classes 1--2, primary)": "OCM-Median + Clear-Only (E10)",
            "OCM-Median + Clear-Only (class 1 thick only)": "OCM-Median + Clear-Only (E10) [class=1 sensitivity]",
            "OCM-Median + CAC (classes 1--2, primary)": "OCM-Median + CAC (E11)",
            "OCM-Median + CAC (class 1 thick only)": "OCM-Median + CAC (E11) [class=1 sensitivity]",
        }
        key = ocm_key_map[lbl]
        cols = ["S0", "S1", "S2", "S3", "F_cloud", "SCG"]
        for ci, met in enumerate(cols):
            pm = parse_pm(parts[1 + ci].replace("\\\\", "").strip())
            exp = src_ocm[(key, met)]
            check_close(f"S8 {key} {met} mean", pm[0], exp[0])
            check_close(f"S8 {key} {met} sd", pm[1], exp[1])
            s8_n += 2
checks["tableS8_verified_values"] = s8_n
if s8_n != 96:
    fail(f"Expected 96 S8 values, found {s8_n}")

# Check MiKTeX main.log if present
log_path = os.path.join(PAPER, "main.log")
if os.path.exists(log_path):
    with open(log_path, encoding="latin-1", errors="ignore") as f:
        log = f.read()
    errs = re.findall(r"^! .*", log, re.M)
    undef_ref = re.findall(r"Reference `[^']+' on page .* undefined", log)
    undef_cit = re.findall(r"Citation `[^']+' on page .* undefined", log)
    overfull = re.findall(r"Overfull \\hbox .*", log)
    underfull = re.findall(r"Underfull \\hbox .*", log)
    pages_m = re.search(r"Output written on main\.pdf \((\d+) pages", log)
    checks["pdf_pages"] = int(pages_m.group(1)) if pages_m else None
    checks["latex_errors"] = len(errs)
    checks["undefined_refs"] = len(undef_ref)
    checks["undefined_cites"] = len(undef_cit)
    checks["overfull_hbox"] = len(overfull)
    checks["underfull_hbox"] = len(underfull)
    if errs:
        fail(f"LaTeX errors: {errs[:5]}")
    if undef_ref or undef_cit:
        fail(f"Undefined refs/cites: {undef_ref[:3]} {undef_cit[:3]}")
    if overfull:
        fail(f"Overfull hbox ({len(overfull)}): {overfull[:5]}")
    if underfull:
        fail(f"Underfull hbox ({len(underfull)}): {underfull[:5]}")

# Check v17 baseline untouched (no file modified after 2026-12-30)
v17_newest = max(os.path.getmtime(os.path.join(r, fn)) for r, _, fns in os.walk(V17_ORIG) for fn in fns)
v18_newest = max(os.path.getmtime(os.path.join(PAPER, "sections", fn)) for fn in os.listdir(os.path.join(PAPER, "sections")))
checks["v17_untouched"] = (v17_newest < v18_newest - 3600)
if not checks["v17_untouched"]:
    fail("v17 baseline appears recently modified!")

out = {"PASS": len(failures) == 0, "checks": checks, "failures": failures}
out_path = os.path.join(EXP, "phase5_v18_scripts", "scan_v18_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
sys.exit(0 if out["PASS"] else 1)
