#!/usr/bin/env python3
"""Create leader-facing PDF and DOCX versions of the CAC final result."""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "评估运行_20261121"
ANALYSIS = json.loads((RUN / "tables" / "analysis.json").read_text(encoding="utf-8"))
GATE = ANALYSIS["gate"]
SUMMARY = {(r["group"], r["setting"], r["scene"], r["region"], r["metric"]): r
           for r in ANALYSIS["summary"]}
PAIRS = {(r["comparison"], r["setting"], r["scene"], r["region"], r["metric"]): r
         for r in ANALYSIS["pairs"]}
PLANTED = ANALYSIS["planted"]
SCENES = ("S0", "S1", "S2", "S3")


def fnum(value, places=2, sign=False):
    if value is None or value == "":
        return "NA"
    number = float(value)
    return f"{number:+.{places}f}" if sign else f"{number:.{places}f}"


def scene_mean(scene):
    vals = [float(GATE["scenes"][scene]["seeds"][seed]["cac"]) for seed in
            ("20261113", "20261114", "20261115")]
    return sum(vals) / 3 * 100


def scene_a_mean(scene):
    vals = [float(GATE["scenes"][scene]["seeds"][seed]["a"]) for seed in
            ("20261113", "20261114", "20261115")]
    return sum(vals) / 3 * 100


def summary_text():
    means = {scene: float(GATE["scenes"][scene]["mean_pp"]) for scene in SCENES}
    failed = [scene for scene in SCENES if not GATE["scenes"][scene]["pass"]]
    if GATE["overall_pass"]:
        return ("主门槛通过。S0 均值 %+.2fpp（门槛 ≥ -1）；S1–S3 均值 %+.2f / %+.2f / %+.2f pp"
                "（门槛 ≥ +2 且三 seed 全部严格为正）。CAC 保留为候选方法，进入组长独立复核。"
                % (means["S0"], means["S1"], means["S2"], means["S3"]))
    parts = []
    for scene in failed:
        parts.append("%s 均值 %+.4fpp，门槛 %spp" %
                     (scene, means[scene], GATE["scenes"][scene]["threshold_pp"]))
    return ("主门槛未通过。" + "；".join(parts) +
            "。按预登记规则，任一主门槛未通过即终止 CAC，保留三颗种子与负结果，按收缩版论文处理。"
            "（S1–S3 均值分别为 %+.2f / %+.2f / %+.2f pp，但 S0 未过门槛，不能据此判定通过。）"
            % (means["S1"], means["S2"], means["S3"]))


def gate_rows():
    rows = [["场景", "A 均值", "CAC 均值", "Δ13", "Δ14", "Δ15", "Δ 均值", "门槛", "判定"]]
    for scene in SCENES:
        item = GATE["scenes"][scene]
        seeds = item["seeds"]
        rows.append([
            scene,
            f"{scene_a_mean(scene):.2f}",
            f"{scene_mean(scene):.2f}",
            fnum(seeds["20261113"]["delta_pp"], sign=True),
            fnum(seeds["20261114"]["delta_pp"], sign=True),
            fnum(seeds["20261115"]["delta_pp"], sign=True),
            fnum(item["mean_pp"], sign=True),
            item["threshold_pp"],
            "PASS" if item["pass"] else "FAIL",
        ])
    return rows


def comparator_rows():
    rows = [["场景", "CAC", "A", "Δ CAC-A", "B30", "Δ CAC-B30", "B50", "Δ CAC-B50"]]
    for scene in SCENES:
        cac = float(SUMMARY[("CAC", "main", scene, "whole", "forest_macro_f1")]["mean_percent"])
        a = float(SUMMARY[("A", "main", scene, "whole", "forest_macro_f1")]["mean_percent"])
        b30 = float(SUMMARY[("B_ind_30pct", "main", scene, "whole", "forest_macro_f1")]["mean_percent"])
        b50 = float(SUMMARY[("B_ind_50pct", "main", scene, "whole", "forest_macro_f1")]["mean_percent"])
        da = float(PAIRS[("CAC-A", "main", scene, "whole", "forest_macro_f1")]["mean_pp"])
        db30 = float(PAIRS[("CAC-B_ind_30pct", "main", scene, "whole", "forest_macro_f1")]["mean_pp"])
        db50 = float(PAIRS[("CAC-B_ind_50pct", "main", scene, "whole", "forest_macro_f1")]["mean_pp"])
        rows.append([scene, f"{cac:.2f}", f"{a:.2f}", f"{da:+.2f}", f"{b30:.2f}",
                     f"{db30:+.2f}", f"{b50:.2f}", f"{db50:+.2f}"])
    return rows


def planted_means():
    out = {}
    for scene in SCENES:
        for comparison in ("CAC-A", "CAC-B_ind_30pct", "CAC-B_ind_50pct"):
            vals = [float(r["delta_pp"]) for r in PLANTED
                    if r["comparison"] == comparison and r["setting"] == "main"
                    and r["scene"] == scene and r["delta_pp"] != ""]
            out[(scene, comparison)] = sum(vals) / len(vals) if vals else None
    return out


def make_pdf(path: Path) -> None:
    pdfmetrics.registerFont(TTFont("CJK", "C:/Windows/Fonts/simhei.ttf"))
    base = getSampleStyleSheet()
    title = ParagraphStyle("CJKTitle", parent=base["Title"], fontName="CJK",
                           fontSize=19, leading=26, alignment=1)
    h1 = ParagraphStyle("CJKH1", parent=base["Heading1"], fontName="CJK",
                        fontSize=13, leading=19, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("CJKBody", parent=base["BodyText"], fontName="CJK",
                          fontSize=9.5, leading=14, wordWrap="CJK")
    small = ParagraphStyle("CJKSmall", parent=body, fontSize=8, leading=11, wordWrap="CJK")
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title="CAC 统一评估与最终结果", author="高辉侧")
    story = [Paragraph("CAC 统一评估与最终结果", title),
             Paragraph("日期：2026-11-21　执行：高辉侧（组长转达代办阮侧统一评估）　官方 test 未访问", small),
             Spacer(1, 5 * mm),
             Paragraph("结论", h1),
             Paragraph(summary_text(), body),
             Paragraph("失败幅度按未舍入原始值计算；未四舍五入、未调阈值、未换种子或重训。" if not GATE["overall_pass"] else "", body),
             Spacer(1, 3 * mm),
             Paragraph("主门槛 CAC-A（forest_macro_f1, whole, 百分点）", h1)]
    table = Table(gate_rows(), repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "CJK"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA7B8")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(table)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("主场景对照（三种子均值，forest_macro_f1, whole）", h1))
    table2 = Table(comparator_rows(), repeatRows=1)
    table2.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "CJK"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA7B8")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))
    story.append(table2)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("人工林 F1 均值差（主场景 whole，百分点）", h1))
    pm = planted_means()
    planted_rows = [["场景", "CAC-A", "CAC-B30", "CAC-B50"]]
    for scene in SCENES:
        planted_rows.append([scene,
                             fnum(pm[(scene, "CAC-A")], sign=True),
                             fnum(pm[(scene, "CAC-B_ind_30pct")], sign=True),
                             fnum(pm[(scene, "CAC-B_ind_50pct")], sign=True)])
    table3 = Table(planted_rows, repeatRows=1)
    table3.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "CJK"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA7B8")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))
    story.append(table3)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("边界", h1))
    for text in (
        "官方 test 未访问；合同 official_test_allowed=false，本结果不解锁 test。",
        "本轮未重新训练；A 与 B_ind 50% 复用归档结果，B_ind 30% 派生为本轮补评。",
        "原计划由阮执行统一评估，本轮按组长转达由高辉侧代办，结果标注 operator=GAOHUI_SIDE。",
        "完整逐 seed、逐场景、逐区域、逐指标见表格 CSV 与 06_门槛结论.json。",
    ):
        story.append(Paragraph("- " + text, body))
    doc.build(story)


def make_docx(path: Path) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(10)
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    title = doc.add_heading("CAC 统一评估与最终结果", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("日期：2026-11-21　执行：高辉侧（组长转达代办阮侧统一评估）　官方 test 未访问")
    doc.add_heading("结论", level=1)
    doc.add_paragraph(summary_text())
    if not GATE["overall_pass"]:
        doc.add_paragraph("失败幅度按未舍入原始值计算；未四舍五入、未调阈值、未换种子或重训。")
    doc.add_heading("主门槛 CAC-A（forest_macro_f1, whole, 百分点）", level=1)
    add_table(doc, gate_rows())
    doc.add_heading("主场景对照（三种子均值，forest_macro_f1, whole）", level=1)
    add_table(doc, comparator_rows())
    doc.add_heading("人工林 F1 均值差（主场景 whole，百分点）", level=1)
    pm = planted_means()
    rows = [["场景", "CAC-A", "CAC-B30", "CAC-B50"]]
    for scene in SCENES:
        rows.append([scene, fnum(pm[(scene, "CAC-A")], sign=True),
                     fnum(pm[(scene, "CAC-B_ind_30pct")], sign=True),
                     fnum(pm[(scene, "CAC-B_ind_50pct")], sign=True)])
    add_table(doc, rows)
    doc.add_heading("边界", level=1)
    for text in (
        "官方 test 未访问；合同 official_test_allowed=false，本结果不解锁 test。",
        "本轮未重新训练；A 与 B_ind 50% 复用归档结果，B_ind 30% 派生为本轮补评。",
        "原计划由阮执行统一评估，本轮按组长转达由高辉侧代办，结果标注 operator=GAOHUI_SIDE。",
        "完整逐 seed、逐场景、逐区域、逐指标见表格 CSV 与 06_门槛结论.json。",
    ):
        doc.add_paragraph(text, style="List Bullet")
    doc.save(path)


def add_table(doc, rows):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)


def main() -> int:
    pdf = ROOT / "给组长_CAC最终结果_20261121.pdf"
    docx = ROOT / "给组长_CAC最终结果_20261121.docx"
    make_pdf(pdf)
    make_docx(docx)
    print(json.dumps({"pdf": str(pdf), "docx": str(docx)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
