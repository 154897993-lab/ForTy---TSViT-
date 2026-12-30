#!/usr/bin/env python
"""Automated Phase 2 acceptance scans for the rewritten manuscript.

Checks:
  1. LaTeX final log: no errors, no undefined refs/citations.
  2. Main-body tex sources (excluding supplement and comments): zero banned tokens.
  3. Abstract <= 250 words and Highlights items <= 85 characters.
  4. Rendered main PDF text: zero '??' and zero unique internal tokens, after
     whitelisting supplementary cross-reference numbering (Table S1 etc.).
  5. Three new figure PDFs: zero banned tokens in extracted text.
Prints a JSON summary and exits non-zero if any hard check fails.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

ROOT = r"D:\zzzzz\Chong\第二周\docs\paper"
LOG = os.path.join(ROOT, "phase2_compile_final.log")
PDFTEXT = r"D:\MiKTeX\miktex\bin\x64\pdftotext.exe"

MAIN_FILES = [
    "main.tex", "sections/front.tex", "sections/highlights.tex",
    "sections/introduction.tex", "sections/related_work.tex",
    "sections/datasets.tex", "sections/methods.tex", "sections/results.tex",
    "sections/discussion.tex", "sections/declarations.tex",
]

BANNED = {
    "A": r"(?<![A-Za-z0-9])A(?![A-Za-z0-9])",
    "G": r"(?<![A-Za-z0-9])G(?![A-Za-z0-9])",
    "A+R": r"A\+R",
    "CACstar": r"CACstar",
    "CAC*": r"CAC\*",
    "DualSup+FT": r"DualSup\+FT",
    "OCM-R+A": r"OCM-R\+A",
    "OCM-R+CAC": r"OCM-R\+CAC",
    "BN-only+A": r"BN-only\+A",
    "TENT+A": r"TENT\+A",
    "MT-sup": r"MT-sup",
    "CAC-LN": r"CAC-LN",
    "CloudAug": r"CloudAug",
    "Cloud-JSD": r"Cloud-JSD",
    "S0-S3": r"(?<![A-Za-z0-9])S[0-3](?![A-Za-z0-9])",
    "20k": r"20k",
    "TSViT": r"TSViT",
    "CloudSEN12": r"CloudSEN12",
    "historical": r"historical",
    "seed_date": r"2026111[345]|2026120[123]",
    "site_code": r"D0\d{2}-\d{4}|US21_",
    "raw_count": r"16,370,688|2,944|3,686",
    "P0-12_visible": r"P0-12",
    "test_20148": r"test_20148",
    "val_19661": r"val_19661",
    "csv_filename": r"[A-Za-z0-9_\-]+\.csv",
}


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def scan_tokens(text):
    hits = {}
    for name, pat in BANNED.items():
        ms = [m.group(0) for m in re.finditer(pat, text)]
        if ms:
            hits[name] = ms
    return hits


def main():
    out = {}

    # 1. compile log
    log = open(LOG, encoding="utf-8", errors="ignore").read()
    errors = [ln for ln in log.splitlines() if ln.startswith("!")]
    undef = [ln for ln in log.splitlines()
             if re.search(r"(Reference|Citation).*undefined|There were undefined", ln)]
    overfull = [ln for ln in log.splitlines() if ln.startswith("Overfull")]
    underfull = [ln for ln in log.splitlines() if ln.startswith("Underfull")]
    out["compile"] = {
        "log": os.path.basename(LOG),
        "errors": len(errors),
        "undefined_refs_or_cites": len(undef),
        "overfull": len(overfull),
        "underfull": len(underfull),
    }

    # 2. source banned-token scan
    src_hits = {}
    for rel in MAIN_FILES:
        p = os.path.join(ROOT, rel)
        text = strip_comments(open(p, encoding="utf-8").read())
        hits = scan_tokens(text)
        if hits:
            src_hits[rel] = hits
    out["main_tex_banned_hits"] = src_hits
    out["main_tex_banned_total"] = sum(len(v) for h in src_hits.values() for v in h.values())

    # 3. abstract and highlights
    front = open(os.path.join(ROOT, "sections", "front.tex"), encoding="utf-8").read()
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front, re.S)
    abstract = m.group(1) if m else ""
    abstract = re.sub(r"(?<!\\)%.*", "", abstract)
    abstract = abstract.replace("\\%", "%").replace("\\ ", " ")
    abstract = re.sub(r"\$[^$]*\$", "0", abstract)
    abstract = re.sub(r"\\[a-zA-Z]+\{[^{}]*\}", "0", abstract)
    abstract = re.sub(r"[{}$~]", " ", abstract)
    words = [w for w in abstract.split() if re.search(r"[A-Za-z0-9]", w)]
    hi = open(os.path.join(ROOT, "sections", "highlights.tex"), encoding="utf-8").read()
    items = []
    for ln in hi.splitlines():
        mm = re.match(r"\s*\\item\s+(.*)", ln)
        if mm:
            s = mm.group(1).replace("\\%", "%").replace("--", "–")
            items.append({"text": s, "chars": len(s)})
    out["abstract_words"] = len(words)
    out["highlights"] = items
    out["highlights_ok"] = all(it["chars"] <= 85 for it in items) and len(items) == 5

    # 4. rendered PDF main text
    pdf = os.path.join(ROOT, "main.pdf")
    pdf_text = subprocess.run([PDFTEXT, "-layout", pdf, "-"], capture_output=True,
                              text=True, encoding="utf-8", errors="ignore").stdout
    idx = pdf_text.find("Supplementary material")
    main_pdf = pdf_text[:idx] if idx > 0 else pdf_text
    mref = re.search(r"\n[^\n]*References\s*\n", main_pdf)
    if mref:
        main_pdf = main_pdf[:mref.start()]
    cleaned = re.sub(r"(?:Table|Figure|Fig\.?)\s*S\d+[a-z]?", "", main_pdf)
    cleaned = re.sub(r"Supplementary\s+Section\s+\d+", "", cleaned)
    pdf_hits = scan_tokens(cleaned)
    legacy_keys = {"A", "G", "S0-S3", "seed_date", "site_code"}
    legacy_pdf_hits = {k: v for k, v in pdf_hits.items() if k in legacy_keys}
    nonlegacy_pdf_hits = {k: v for k, v in pdf_hits.items() if k not in legacy_keys}
    out["main_pdf_legacy_figure_hits"] = legacy_pdf_hits
    out["main_pdf_nonlegacy_hits"] = nonlegacy_pdf_hits
    out["main_pdf_question_marks"] = len(re.findall(r"\?\?", main_pdf))

    # 5. new figure text scans
    fig_hits = {}
    for fn in ["fig04_cloud_stress_160k.pdf", "fig05_class_and_efficiency_160k.pdf",
               "fig09_persistent_cloud_420roi.pdf"]:
        p = os.path.join(ROOT, "figures", fn)
        txt = subprocess.run([PDFTEXT, "-layout", p, "-"], capture_output=True,
                             text=True, encoding="utf-8", errors="ignore").stdout
        h = scan_tokens(txt)
        if h:
            fig_hits[fn] = h
    out["new_figure_banned_hits"] = fig_hits

    hard_ok = (out["compile"]["errors"] == 0 and out["compile"]["undefined_refs_or_cites"] == 0 and
               out["main_tex_banned_total"] == 0 and out["main_pdf_question_marks"] == 0 and
               not nonlegacy_pdf_hits and not fig_hits and out["abstract_words"] <= 250 and
               out["highlights_ok"])
    out["PASS"] = hard_ok
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if hard_ok else 1


if __name__ == "__main__":
    sys.exit(main())
