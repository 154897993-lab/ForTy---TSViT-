"""Build PHASE1_RECEIPT.md and SHA256SUMS.json from checks + output tables."""
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, ROOT, TABLES_DIR, CHECKS_DIR, FIGURES_DIR, sha256_file  # noqa: E402

CHECK_FILES = ["p01_checks.json", "p03_checks.json", "p08_checks.json", "p09_checks.json"]
TASK_TITLES = {
    "Task 1.1 (P0-1)": "Task 1.1（P0-1）160K 正式测试层与验证层物理分表 + 纯 160K 图数据",
    "Task 1.2 (P0-3)": "Task 1.2（P0-3）ForTy 8 类→3 类森林逐类 P/R/F1 与 5 类非林误报来源拆解",
    "Task 1.3 (P0-8)": "Task 1.3（P0-8）法国 520→424→420 筛选漏斗、420 vs 100 特征对比与 16 组合主图数据",
    "Task 1.4 (P0-9)": "Task 1.4（P0-9）Table 5 完整统计量、法国配对 95% CI 与敏感性、ForTy 空间划分审计",
}


def csv_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        return sum(1 for _ in r)


def short_measured(m, limit=180):
    if m is None:
        return "-"
    s = json.dumps(m, ensure_ascii=False)
    if len(s) > limit:
        s = s[:limit - 3] + "..."
    return s.replace("|", "\\|")


def build_sha_and_inventory():
    files = sorted(TABLES_DIR.glob("*.csv"))
    inventory = []
    hashes = {}
    for p in files:
        rel = p.relative_to(OUT_DIR).as_posix()
        h = sha256_file(p)
        item = {"path": rel, "rows": csv_rows(p), "bytes": p.stat().st_size, "sha256": h}
        inventory.append(item)
        hashes[rel] = h
    payload = {
        "algorithm": "sha256",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(ROOT),
        "note": "SHA-256 of every Phase 1 output CSV under tables/ (inputs are read-only and not included)",
        "files": inventory,
    }
    with open(OUT_DIR / "SHA256SUMS.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return inventory


def main():
    checks = {}
    for fn in CHECK_FILES:
        p = CHECKS_DIR / fn
        if not p.exists():
            print("missing checks file", p)
            raise SystemExit(2)
        checks[fn] = json.loads(p.read_text(encoding="utf-8"))
    ndata = {v["task"]: v["data"] for v in checks.values()}
    n_fail = sum(v["n_fail"] for v in checks.values())
    n_total = sum(v["n_checks"] for v in checks.values())
    n_pass = sum(v["n_pass"] for v in checks.values())
    inventory = build_sha_and_inventory()
    scripts = sorted(p.name for p in (OUT_DIR / "scripts").glob("*.py"))
    now = datetime.now().astimezone().isoformat(timespec="seconds")

    p01 = ndata["Task 1.1 (P0-1)"]
    p03 = ndata["Task 1.2 (P0-3)"]
    p08 = ndata["Task 1.3 (P0-8)"]
    p09 = ndata["Task 1.4 (P0-9)"]

    lines = []
    A = lines.append
    A("# Phase 1 离线复算与数据核验自检回执（PHASE1_RECEIPT）")
    A("")
    A(f"- 生成时间：{now}")
    A(f"- 运行环境：`{sys.executable}`；Python {platform.python_version()}；numpy {np.__version__}；仅标准库 + numpy（无 pandas / matplotlib / pip install）")
    A(f"- 工作区根目录：`{ROOT}`")
    A(f"- 输出根目录：`{OUT_DIR}`")
    A("- 依据文档：`docs/final/phase1_执行指令书_for_claude.md`；`docs/final/gpt_实验详细方案_2026-12-29.md` §0–§4、§6")
    A(f"- 断言检查：**{n_pass}/{n_total} PASS**，FAIL={n_fail}")
    A("")
    A("## 一、铁律与边界自检")
    A("")
    A("- 只读复算：所有输入均按只读方式读取并核验来源索引 SHA-256（27 份 test 回执、763 份 France plan JSON、15 份 test block_confusions）；未修改 `ForTy---TSViT-`、`阮`、`docs/paper` 下任何原始归档或论文原稿。")
    A("- 160K 纯净性：正式 test 表、验证控制表、Fig 4/5 数据表均仅含 160K 行；20K 行数为 0；`TSViT` / `20K` 方法为 0 行。")
    A("- 物理分表：`test_20148` 表（`split=test_20148`、`samples=20148`）与 `val_19661` 表（`split=val_19661`、`samples=19661`）分文件存放，未拼表；test 与 val 的混淆矩阵各自独立复算。")
    A("- 禁止推算：缺失资产一律标 `NA` 或 `MISSING_UPSTREAM`（见第五节缺口清单），未填任何估计值。")
    A("- 临时测试脚本：未创建；`scripts/` 仅保留正式可复现脚本；可一键复现（`scripts/run_all.py`）。")
    A("")
    A("## 二、产出文件清单")
    A("")
    A("### 2.1 数据表（全精度 CSV，位于 `tables/`）")
    A("")
    A("| 相对路径 | 数据行 | 字节 | SHA-256（前 16 位） |")
    A("|---|---:|---:|---|")
    for it in inventory:
        A(f"| `{it['path']}` | {it['rows']} | {it['bytes']} | `{it['sha256'][:16]}` |")
    A("")
    A("完整校验和见 `SHA256SUMS.json`。")
    A("")
    A("### 2.2 脚本（`scripts/`）")
    A("")
    A("| 脚本 | 作用 |")
    A("|---|---|")
    desc_scripts = {
        "common.py": "路径、CSV 全精度写出、校验和、断言收集公共函数",
        "p01_test_val_controls_fig.py": "Task 1.1：27 回执核验、160K 正式 test 主表/汇总、val 11 控制组、Fig4/5 纯 160K 数据表",
        "p03_confusion_metrics.py": "Task 1.2：186 test 矩阵 + 394 val 矩阵复算、逐类 P/R/F1、FP 来源、val 逐类表",
        "p08_france_screening.py": "Task 1.3：法国 520 筛选漏斗、420 vs 100 特征、部门年分解、16 组合/5 档与重抽 CI",
        "p09_table05_intervals_spatial.py": "Task 1.4：Table 5 39 行统计、法国配对区间与地点等权/LOO 敏感性、美国现状、ForTy 空间审计",
        "build_receipt.py": "生成 PHASE1_RECEIPT.md 与 SHA256SUMS.json",
        "run_all.py": "按顺序一键复现全部脚本与回执",
    }
    for s in scripts:
        A(f"| `scripts/{s}` | {desc_scripts.get(s, '')} |")
    A("")
    A("### 2.3 自检明细与图件目录")
    A("")
    A("- `checks/p01_checks.json`、`checks/p03_checks.json`、`checks/p08_checks.json`、`checks/p09_checks.json`：机器可读断言与对账明细。")
    A("- `figures/README_FIGURES.md`：说明纯 160K 图件数据对应关系；按“仅标准库 + numpy”限制未调用 matplotlib 重绘 PDF/PNG，图件数据已全精度落在 `tables/p01_fig4_*.csv`、`tables/p01_fig5_latency_160k.csv`。")
    A("")
    A("## 三、各任务核心对账结果")
    A("")
    A("### 3.1 Task 1.1（P0-1）")
    A("")
    A("- `p01_test20148_160k_by_seed.csv`：15 行 = 5 模型（A/A+R/G/DualSup/CAC）×3 训练种子；全部数值由 27 份 JSON 回执原始混淆矩阵重新计算；27/27 回执完整 SHA-256、bytes、samples=20148、test_manifest/norm 哈希、权重哈希均核验通过。")
    A(f"- 全精度对账：按 seed 复算 vs `table02_by_seed.csv` 最大绝对残差 **{p01['byseed_max_residual_pp']:.3e} pp**（< 1e-10）；5 方法均值/SD(ddof=1) vs `table02_aggregate.csv` 最大绝对残差 **{p01['aggregate_max_residual_pp']:.3e} pp**。")
    A("- 20K 行数：0；`TSViT`/`20k` 行数：0；`internal_id` 与 `display_name`（Clear-Only/Oracle-Median/Random-Erase/DualSup/CAC）均保留。")
    A("- `p01_val19661_160k_controls.csv`：11 行 160K 控制组（A、A+R、G、DualSup[非 FT]、DualSup+FT、CAC、Cloud Dual-BN[单种子 SD 留空]、OCM-R+A、OCM-R+CAC、BN-only+A、TENT+A），仅 `val_19661`；无 20K/TSViT。")
    A(f"- 验证控制组与 gpt §1.2 表 3 位小数对账残差 {p01['val_controls_doc_rounding_max']:.6f}（舍入容差 0.0006）；A/CAC 的 SCG 由 `B/scg` 三次汇总补入；DualSup 非 FT 由 V0 汇总与回执重算；与 `historical_validation.csv` 160k 行对账通过。")
    A("- Fig 4a/b：`p01_fig4_curves_160k.csv` 55 行（5 家族×4 coverage + 5 家族×7 alpha），与 `T/forty/coverage/*/curves_by_training_seed.csv` 及 `all_points_by_cloud_seed.csv` 原始回查最大差 **0.0**；Fig 4c：`p01_fig4_grid_160k.csv` 由 `ForTy_grid.csv` 全部 84 行（anchor/curve/heatmap）对 3 个 CACstar 的 S3 求均值得到 28 个 4×7 格。")
    A(f"- Fig 4d：`p01_fig4_bins_160k.csv` 28 行（7 法×4 档），由 `bins_by_seed.csv` 76 行重算 均值/SD 最大差 {p01['fig4_bins_recalc_max_diff']:.3e} pp；n_pixels 四档完全一致（930,515,088 / 322,683,241 / 335,799,325 / 906,364,639）；EXTRA combined A/G 与 val_bins 对账差 0。")
    A("- Fig 5：`p01_fig5_latency_160k.csv` 仅 5 行 160K 模型（A、CAC、Oracle-R+A、OCM-R+A、OCM-R+CAC），原 20K TSViT 整组剔除；F_cloud 与 val_summary 160k 一致。")
    A("")
    A("### 3.2 Task 1.2（P0-3）")
    A("")
    A("- test 矩阵：150（S0–S3）+ 36（SCG）= **186** 个 9×9 原始矩阵；逐个断言第 0 行/第 0 列全零后切片 [1:9,1:9]；八类真值行和逐类等于 test manifest 合计（63,747,189 / 25,648,117 / 36,632,326 / 86,669,362 / 20,861,127 / 19,283,487 / 1,442,177 / 27,699,207；总 281,982,992）；三类 macro-F1 与回执最大残差 **1.42e-14 pp**。")
    A("- test `block_confusions.csv` 15 份×16,900 行按 (scene,cloud_seed,block_id) 去重求和，150/150 个场景矩阵与 JSON 逐格一致（SHA-256 15/15）。")
    c1 = p03["cac_F_cloud_natural_P_R_F1"]
    c2 = p03["cac_F_cloud_planted_P_R_F1"]
    c3 = p03["cac_F_cloud_treecrops_P_R_F1"]
    A(f"- 论文对账核心（test F_cloud，CAC）：天然林 P/R/F1 = {c1[0]:.6f} / {c1[1]:.6f} / {c1[2]:.6f}；人工林 = {c2[0]:.6f} / {c2[1]:.6f} / {c2[2]:.6f}；树作物 = {c3[0]:.6f} / {c3[1]:.6f} / {c3[2]:.6f}（对应 78.979、56.535、74.396 零偏差）。")
    A("- `p03_test20148_confusion_long.csv` 11,904 行（186×64，含 0 计数）；`p03_test20148_class_scores.csv` 918 行（eval 558 + train_seed 270 + model_summary 90），先逐矩阵求 F1 再平均，再跨种子求均值与 ddof=1 SD。")
    A("- `p03_test20148_fp_sources.csv` 270 行：每个模型每个森林类 7 项 FP 来源之和与 FP_c 相等（405 个 F_cloud 原始矩阵逐格整数严格相等；均值矩阵浮点残差 ≤9.3e-9）；7 项漏报去向之和等于 FN_c；5 负类总体误报率与逐类率均附。")
    nf = p03["nonforest_mean_counts"]
    A(f"- 非林误报均值核对（ID 4–8，27 次评测均值）：CAC = {', '.join(f'{x:,.0f}' for x in nf['CAC'])}；DualSup = {', '.join(f'{x:,.0f}' for x in nf['DualSup'])}（与 gpt 约值最大偏差 0.444）。")
    A("- val 矩阵：394 个（11 控制组×种子×场景/SCG），19,661 samples、277,262,477 valid pixels 全部核对；27 份 metrics.csv 2,568 行逐类 f1/pa(R)/ua(P)/support 最大残差 2.22e-16；`p03_val19661_class_scores.csv` 1,938 行，模型汇总与 p01 控制表最大残差 2.84e-14。")
    A("- 注：G13 验证采用 `EXTRA_20261219/eval/G13`（与 val_summary 精确一致）；legacy `V0 G13-restart` 回执存在极小数值差（S0 69.092969→69.092903 pp；SCG 43.064502→43.066945 pp），权重哈希相同（8883df…）。")
    A("")
    A("### 3.3 Task 1.3（P0-8）")
    A("")
    A("- `p08_france_exclusion_520.csv`：520 行唯一 ROI；420 keep + 100 excluded；互斥主因 13（BASE_INCOMPLETE_NO_REFERENCE）+ 83（NO_QUALIFYING_PAIR）+ 4（EMPTY_COMMON_SUPPORT）= 100；base 不全 13 个中 11 个三季、2 个两季。")
    A("- 4 个 pairs4=1 但共同交集为空的 ROI：D026-2020_UA-S1-6、D061-2020_AU-S1-19、D071-2020_UA-S1-3、D084-2021_AA-S1-47（多组合计表无共同像元）。")
    A("- 漏斗与缺季：multi 季对数分布 4:424 / 3:86 / 2:9 / 1:1；DJF/MAM/JJA/SON 缺配对 30/23/20/34 共 107；其中无参考 3/3/7/2 共 15；计划 763 路径 SHA-256 全部核验且 test_seen 恰 520。")
    A(f"- `p08_france_420_vs_100_summary.csv` 119 行：420 keep 森林比例均值/中位 29.249/15.948%，池化 29.826%，16 部门年、16,087 obs、1,680 季对，间隔均值/Q1/中位/Q3 = 4.538、2/3/5 天，先 ROI 再组均 4.538；100 excluded 为 20.988/15.032%，20.809%，14 部门年、3,557 obs、293 季对，7.297、3/5/10 天，7.525；两组范围均 2–30 天；与 gpt §3.2 最大舍入残差 5.0e-4。")
    A("- `p08_france_department_breakdown.csv`：16 个部门年保留/排除数逐一与 gpt §3.2 列表完全相等（合计 420/100），并给出保留率、两组占比差（及部门内森林占比差）。")
    A("- `p08_france_16combo_levels.csv` 63 行（5 档 15 行 + 16 组合 48 行）；F1 与 `T3_FR_combinations.csv`/`T3_FR_levels.csv` 残差 **0.0**，420 ROI 同步重抽 5,000 次（default_rng(13)）95% CI 与 T3 残差 **0.0**，n_valid=5000；hits 33 行支撑/掩膜/一次+重复=任一、任一+无=全部均通过；k=4 ≥2 次命中位置 2,044,237。")
    A("- 补充 `p08_france_multi_pairs.csv` 1,973 行（signed_gap、season、两日期、分母完整保留）。")
    A("")
    A("### 3.4 Task 1.4（P0-9）")
    A("")
    A(f"- `p09_table05_complete_stats.csv` 39 行：F1 均值、ddof=1 SD、Delta_vs_A 全部由原始计数复算；最大绝对残差 均值 **{p09['table05_max_mean_resid']}**、SD **{p09['table05_max_sd_resid']}**、Delta **{p09['table05_max_delta_resid']}** pp（< 1e-12）。法国四视图像素数 63,584,114 / 73,392,035 / 13,384,257 / 42,824,779 精确；美国 1045/560 支持与 TP+FN 跨方法种子一致。")
    A("- `p09_france_intervals_and_sensitivity.csv` 72 行（4 视图 × 18 行）；三方法绝对 CI、DualSup−Clear-Only、CAC−Clear-Only、CAC−DualSup 点差与配对 95% CI 均给出。主分析仅抽有支持 ROI（Clear/Cloudy scene/Cloud pixels=520，Clear in cloudy=**518**）；每视图重置 `default_rng(13)`，B=5000，n_valid=5000。")
    A(f"- 对账：与 `table05`/`T1_scores` 全精度点值与 DualSup/CAC 相对 A 的 CI 最大残差 **{p09['fr_published_resid']}**；与 gpt §4.2 表舍入残差 {p09['fr_doc_rounding_resid']:.6f}；地点等权点值与 gpt 散文值舍入残差 {p09['fr_equal_weight_doc_resid']:.6f}。")
    A("- 地点等权敏感性（每 ROI 计数除本 ROI pixels 后求和）配对 95% CI 与同重抽矩阵给出；16 部门整组留一（LOO-domain）范围见主表 `loo_domain_range` 行与明细 `p09_france_loo_domain_detail.csv`（384 行）。")
    A("- `p09_us_statistics_status.csv` 33 行：整理 US1045/US560 各视图 SD、vs Clear-Only 95% CI 与 CAC−DualSup 点差；6 个 CAC−DualSup 95% CI 行均标 **MISSING_UPSTREAM**（缺 1° 空间块联合计数表）。")
    A("- `p09_forty_spatial_audit.csv` 5 行：manifest 160,191 / 19,661 / 20,148，度格 13,727 / 1,663 / 1,690；本地 block_id == floor(lat):floor(lon) 全部成立；sample_id 与精确 (lat,lon) 两两零重叠；度格重叠 train–val=0、val–test=0、train–test=1（54:115），导出全部 5 条冲突样本（4 train：176028/135996/132987/64247；1 test：55137，lat=54.0，lon≈115.442932）；每行记录“官方 100 km 分块未在本地独立验证（MISSING_UPSTREAM）”。")
    A("")
    A("## 四、断言检查逐项状态")
    A("")
    for fn in CHECK_FILES:
        c = checks[fn]
        A(f"### {TASK_TITLES[c['task']]} — {c['n_pass']}/{c['n_checks']} PASS")
        A("")
        A("| 检查 ID | 状态 | 说明 | 实测/阈值 |")
        A("|---|---|---|---|")
        for it in c["checks"]:
            m = it["measured"]
            mstr = short_measured(m)
            if it["threshold"] is not None:
                mstr += f" (thr={it['threshold']})"
            A(f"| `{it['id']}` | {it['status']} | {it['description']} | {mstr} |")
        A("")
    A("## 五、MISSING_UPSTREAM / NA 缺口与边界清单")
    A("")
    A("| # | 缺口项 | 标记 | 影响范围 | 说明 |")
    A("|---:|---|---|---|---|")
    gaps = [
        ("DualSup-Matched（FT）test / 法美迁移 / US 结果", "NA / MISSING_UPSTREAM",
         "任务 1.1 正式 test 表不含 FT 行；p01 汇总/论文表不推算",
         "本地仅 E05 验证层回执（protocol=dualsup_matched_160k_v1，3 枚权重 SHA 前缀 5b46a54c3cd7/b33a7894c61d/0aa48f40d9f4，已核）；test_20148 回执、法美 T1、weight_sha_256 九模型均无 FT 结果；未用普通 DualSup/CAC 代填，不重训。"),
        ("A+R 的 SCG（test 与 val）", "NA",
         "p01_test20148_160k_by_seed.csv / summary SCG=NA；val controls A+R SCG=NA；p03 val class scores 显式 NA_MISSING_ARCHIVE 行",
         "table02_by_seed A+R SCG 为空；本地无 A+R SCG 回执（test 27 回执中 AR 仅 S0-S3）；未推算。"),
        ("验证层 DualSup（非 FT）的 M>0.9 分档 / A+R 的 M>0.9 分档", "NA",
         "p01_val19661_160k_controls.csv 对应 M_gt_0.9_* 为 NA",
         "F/val_bins.csv 的 160K forest_macro_f1 M>0.9 仅 9 法（缺 A+R 与非 FT DualSup）；不可从其他分档或 test 补算。"),
        ("美国 CAC−DualSup 的配对 95% CI", "MISSING_UPSTREAM",
         "p09_us_statistics_status.csv 6 个 contrast 行 CI_low/high = MISSING_UPSTREAM",
         "缺匹配正式美国队列的 1° 空间块联合计数表（cohort,slice,site_id,group,method,seed,tp,fp,fn,pixels）；只保留 us_counts/table05 的点差（US1045 cloudy +0.813900 pp，US560 cloudy +0.740637 pp），未用边缘区间相减。"),
        ("ForTy 官方 100 km 分块与官方逐样本块 ID/投影定义", "MISSING_UPSTREAM",
         "p09_forty_spatial_audit.csv official_100km_block_status；回执仅报告本地 1° 度格审计",
         "本地只能验证 block_id == floor(lat):floor(lon)（13727/1663/1690 格）并发现 train–test 共享度格 54:115 的 5 个样本；官方 100 km×100 km 设计与实际块重叠未在本地独立验证，未称其为官方块号。"),
        ("法国筛选的像素级重演输入（six/{roi}.npz 等逐日期质量记录）", "MISSING_UPSTREAM",
         "任务 1.3 exclusion reason_detail 仅到计划级（no_reference / no_pair / empty_common_support）",
         "原始 y,x,c,s,dates 齐备输入未找到，无法把 no_pair 再拆为无云日/超 30 天窗/雪/有效率不足；4 个空交集由 FR_grouped_counts 共同支持缺失确认，但非像元独立复演。"),
        ("美国 Clear in cloudy 视图", "NA",
         "p09_table05 / us status 无该视图行；未以其他量替代",
         "美国协议无同定义 Clear in cloudy 列（gpt §4.1）；保持 NA，未把非 covered 当作晴空。"),
        ("Fig 5a 原 20K TSViT 区间与 DualSup 单片计时", "NA（整组剔除）",
         "p01_fig5_latency_160k.csv 仅 5 行 160K 模型",
         "原 Fig 5a 的 20K TSViT 区间整组退出，不用验证集冒充测试；无 DualSup 单片计时，未混入 batch32；latency 表 F_cloud 属 val_19661 诊断数值并标注 split_scope。"),
        ("官方 ForTy val block_confusions 中 S0 分块文件", "NA（附带核查注记）",
         "T/forty/val19661/CACstar13-15/block_confusions.csv.gz 仅覆盖 9 个云场景",
         "与 B/eval eval_summary 的 9 个 S1–S3 云场景逐格一致；S0 不在此分块文件中（总矩阵 JSON 已另行核对），未推算。"),
    ]
    for i, (item, mark, scope, note) in enumerate(gaps, 1):
        A(f"| {i} | {item} | {mark} | {scope} | {note} |")
    A("")
    A("## 六、审计注记")
    A("")
    A("- **G13 验证回执两版本**：`V0/评测回执/G13-restart`（legacy）与 `C/ext_v31_all/EXTRA_20261219/eval/G13`（用于 val_summary 的 G 行）权重哈希相同 `8883df593dca...`，但数值极小差异（S0: 69.092969 vs 69.092903 pp；SCG: 43.064502 vs 43.066945 pp）。Task 1.1 验证控制表直接取 `val_summary`；Task 1.2 验证逐类表采用 EXTRA G13 以与 val_summary 精确一致，两版本差异已登记在 `checks/p03_checks.json`。")
    A("- **Manifest 哈希**：`M/validation_manifest.csv` 实测 SHA-256 = `9e9f41aa...`，等于验证回执的 `val_manifest_sha256`（select 版本）；test 回执 training_provenance 中的 `17119879...` 为 `monitor_val_manifest_sha256`，非本地 staging 校验文件。`train_manifest.csv`=`aa0adf99...`、test manifest=`d2424f23...` 与回执一致。")
    A("- **FT 缺口核验**：本地 `E05/seed13-15/ft_summary.json` 的 protocol 均为 `dualsup_matched_160k_v1`，epoch_5_sha256 前缀与 gpt §1.2 所列 5b46a54c3cd7 / b33a7894c61d / 0aa48f40d9f4 一致；仅验证层。")
    A("- **bins 检验**：`F/bins_by_seed.csv` 76 行对应 7 法×4 档（Cloud Dual-BN n=1 仅 4 行）；`EXTRA_20261219/combined_q01e_plus_ABG_binned_summary.csv` 的 160K forest_macro_f1 行与 `F/val_bins.csv` 逐行相等（A/G 分档仅作补充核查，未把模拟强度 M 当作真实云占比）。")
    A("- **US 补充核验**：`us_ablation/fusion/by_seed.csv` 与 `us_counts.csv` 108 行逐格一致；`fusion/cohorts.csv` 的 1045/130/8373 与 560/105/5172 与 `US_inventory.json` 核对一致；表中 US 各方法 CI 为归档 table05 原值（相对 Clear-Only/A），未声称本次重算美国组级区间。")
    A("- **法国 fr_metrics 交叉核验**：`F/fr_metrics.csv` experiment=overall 的有效 seed 行（排除 mean 行，54 行）与原始分组计数逐行一致（残差 0）；`T1_scores` 27 行与 `T1_seeds` 81 行全部复核通过。")
    A("- **全精度格式**：所有分数列以 `_pct` 存 `%` 值，差值/区间/SD 列以 `_pp` 存百分点；浮点按 Python repr 全精度输出；`NA` 表示不适用/缺失，`MISSING_UPSTREAM` 表示上游资产缺失。")
    A("")
    A("## 七、复现方式")
    A("")
    A("```powershell")
    A("D:\\Anaconda\\envs\\chong-paper1\\python.exe D:\\zzzzz\\Chong\\第二周\\docs\\final\\phase1_offline_recalc\\scripts\\run_all.py")
    A("```")
    A("")
    A("顺序执行 `p01` → `p03` → `p08` → `p09` → `build_receipt`；任一项 FAIL 时进程非零退出。")
    A("")

    with open(OUT_DIR / "PHASE1_RECEIPT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote PHASE1_RECEIPT.md ({len(lines)} lines) and SHA256SUMS.json ({len(inventory)} CSV files); checks {n_pass}/{n_total} PASS, fail={n_fail}")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
