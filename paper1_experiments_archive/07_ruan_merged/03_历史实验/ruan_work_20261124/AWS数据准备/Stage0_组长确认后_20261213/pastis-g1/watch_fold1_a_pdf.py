"""Pick up the verified Fold 1 A-only result and produce the Chinese handoff PDF."""
import hashlib
import io
import json
import subprocess
import time
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import fitz
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import launch_g4 as l
from monitor_g4 import DELIVERY

BASE = "~/pastis-fold1-supplement"
OUT = DELIVERY / "给组长_PASTIS_Fold1纯晴空A组_补测2.pdf"
CONFIG = l.TEMP / "codex-paper1-baseline-jump.conf"
JUMP = f'ProxyCommand=ssh -o ConnectTimeout=8 -o ProxyJump=none -o BatchMode=yes -o StrictHostKeyChecking=yes -F "{CONFIG}" -W %h:%p paper1-baseline-gpu2'
l.HOSTS[0][:0] = ["-o",JUMP,"-o","HostName=172.31.22.176","-o","HostKeyAlias=18.237.94.123"]


def render(data, package_receipt, path):
    package_sha, _ = package_receipt.decode().strip().split(maxsplit=1)
    assert hashlib.sha256(data).hexdigest() == package_sha
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert z.testzip() is None
        raw = z.read("A_test.json")
        test_sha, uri = z.read("A_test.sha256.txt").decode().strip().split(maxsplit=1)
        assert hashlib.sha256(raw).hexdigest() == test_sha
        a = json.loads(raw)
        r = a["training"]
        assert r["fold"] == 1 and r["group"] == "A" and a["patches"] == 496
        assert r["selection_metric"] == "clean validation crop mIoU only"
        assert json.loads(z.read("A/receipt.json")) == r
        comparison = {g: json.loads(z.read(g+"_official.json")) for g in ("CACstar","DualSup")}
        assert all((x["patches"], x["test_manifest_sha256"]) == (a["patches"], a["test_manifest_sha256"]) for x in comparison.values())
    for name,fn in [("CJK","msyh.ttc"),("CJKB","msyhbd.ttc")]:
        pdfmetrics.registerFont(TTFont(name,f"C:/Windows/Fonts/{fn}",subfontIndex=0))
    def p(s, n=11, bold=False, tone="#182022"):
        return Paragraph(escape(s), ParagraphStyle("text", fontName="CJKB" if bold else "CJK",
            fontSize=n, leading=n*1.45, textColor=colors.HexColor(tone), splitLongWords=True))
    parts = [p("PASTIS  /  FOLD 1  /  补测 2",10,True,"#275A51"),Spacer(1,9),
             p("纯晴空 A 组测试结果",23,True),Spacer(1,8),
             p(f"496 个测试地块 · 训练 {r['epochs_completed']} 轮 · 选中第 {r['selected_epoch']} 轮"),
             p("训练只使用三日合成晴空；仅按晴空验证 mIoU 选模。"),Spacer(1,14)]
    rows = [["模型","晴空 mIoU","真实云 mIoU","晴空 F1","真实云 F1"]]
    for name,x in [("A 组",a),("CAC*",comparison["CACstar"]),("DualSup",comparison["DualSup"])]:
        vals = [x["views"][v][m] for m in ("miou","macro_f1") for v in ("clean","cloud")]
        rows.append([name]+[f"{n:.2%}" for n in vals])
    table = Table(rows,colWidths=[65,79,87,68,69],rowHeights=[28]*4)
    table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,1),"CJKB"),("FONTNAME",(0,2),(-1,-1),"CJK"),
        ("FONTSIZE",(0,0),(-1,-1),10),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(1,0),(-1,-1),"RIGHT"),
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E5F0EC")),("BACKGROUND",(0,2),(-1,2),colors.HexColor("#F0F4F3"))]))
    parts += [table,Spacer(1,10),p("晴空为三日合成视图；真实云为单日有云视图。F1 为 Macro F1。",10),Spacer(1,18),p("S3 回读核验",14,True,"#275A51"),Spacer(1,5),
        p("测试结果 SHA-256",10,True),p(test_sha,8),p(uri,7.5),Spacer(1,6),
        p("最终权重 SHA-256",10,True),p(r["checkpoint_sha256"],8),Spacer(1,6),
        p("结果包 SHA-256",10,True),p(package_sha,8),Spacer(1,10),
        p("仅为 Fold 1 补测；原五折 Table 4 不变。",9)]
    tmp = path.with_suffix(".tmp")
    SimpleDocTemplate(str(tmp),pagesize=(420,590),leftMargin=25,rightMargin=25,topMargin=24,bottomMargin=24,
        title="PASTIS Fold 1 纯晴空 A 组补测").build(parts)
    with fitz.open(tmp) as doc:
        assert len(doc)==1
        txt=doc[0].get_text()
        assert rows[1][1] in txt and rows[1][2] in txt and test_sha in txt
    tmp.replace(path)


def main():
    for _ in range(480):
        try:
            rec = l.ssh(0,f"cat {BASE}/Fold1_A_delivery.sha256.txt")
            if rec.returncode == 0 and rec.stdout.strip():
                payload = l.checked(l.ssh(0,f"cat {BASE}/Fold1_A_delivery.zip"),"download verified Fold 1")
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            print(f"Temporary SSH/pickup error: {type(exc).__name__}", flush=True)
            time.sleep(30)
            continue
        if rec.returncode == 0 and rec.stdout.strip():
            render(payload,rec.stdout,OUT)
            OUT.with_suffix(".sha256.txt").write_bytes(rec.stdout)
            print(OUT,flush=True)
            return
        time.sleep(30)
    raise TimeoutError("Fold 1 delivery did not appear within four hours")


if __name__=="__main__":
    main()
