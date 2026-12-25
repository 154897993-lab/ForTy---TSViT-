#!/usr/bin/env python3
"""Assemble Q01e report markdown + JSON from Q01e CSV/JSON outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Q = ROOT / "Q01e"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fnum(x, nd=3):
    if x is None or x == "":
        return "—"
    try:
        v = float(x)
    except Exception:
        return str(x)
    return f"{v:.{nd}f}"


def fmt_ms(m, sd, nd=3):
    if m is None or m == "":
        return "—"
    if sd in (None, ""):
        return f"{float(m):.{nd}f}"
    return f"{float(m):.{nd}f} ± {float(sd):.{nd}f}"


def main():
    bench = jload(Q / "q01e_efficiency_benchmark.json")
    summary_rows = list(csv.DictReader((Q / "q01e_block_abc_summary.csv").open(encoding="utf-8")))
    bsum = list(csv.DictReader((Q / "q01e_binned_summary.csv").open(encoding="utf-8")))
    boot = list(csv.DictReader((Q / "q01e_bootstrap_ci.csv").open(encoding="utf-8")))
    agg_meta = jload(Q / "q01e_aggregation_meta.json") if (Q / "q01e_aggregation_meta.json").is_file() else {}
    e14 = None
    e14p = ROOT / "E14" / "e14_report.json"
    if e14p.is_file():
        j = jload(e14p)
        e14 = j.get("summary_5fold")

    L = []
    L.append("# Q01e 报告：Block C 统一效率、云掩膜分箱与空间块配对 Bootstrap 95% CI")
    L.append("")
    L.append(f"- 生成日期（UTC）：{bench['meta']['generated_utc']}；主机：{bench['meta']['hostname']}")
    L.append("- 合规：`split=validation`、`official_test_accessed=false`、`test_20148_accessed=false`、`pastis_test_accessed=false`")
    L.append("- 硬件：NVIDIA A10G（24GB），PyTorch " + str(bench["meta"]["torch_version"]))
    L.append("- 口径：全量 `val_19661` 标准 F；云掩膜分箱 `S1+S2+S3 × 3 cloud seeds` pooled，真值云掩膜 `M_pix=max over 4 seasons`，仅 `V==1` 像素；bootstrap 2,000 次空间块重采样（1,663 块，seed 20261219）。")
    L.append("")
    L.append("## 一、Block C 端到端效率与显存（A10G）")
    L.append("")
    L.append("测量协议：预热 20 次 + `torch.cuda.synchronize()` 计时 100 个瓦片；batch=1 P50/P95 ms；batch=32 吞吐（3 次预热 + 10 次重复）；峰值显存取 batch=32 阶段 `reset_peak_memory_stats()` 后的 allocated/reserved。ForestUNet 系严格 float32（TF32 关），TSViT patch=8 按规范 BF16 autocast；FLOPs 用 `torch.utils.flop_counter.FlopCounterMode`（batch=1 单次前向）。")
    L.append("")
    L.append("| 管线 / 方法 | Params (M) | FLOPs (G) | 前向次数/瓦片 | batch=1 P50 (ms) | P95 (ms) | batch=32 吞吐 (tiles/s) | 峰值显存 alloc (MB) | reserved (MB) | 来源/说明 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, p in bench["pipelines"].items():
        lat = p.get("latency_batch1_ms") or {}
        status = p.get("status", "")
        if status == "BLOCKED_MISSING_ASSETS":
            L.append(f"| {name} | — | — | — | — | — | — | — | — | **BLOCKED_MISSING_ASSETS**：{p.get('note','缺失权重/未执行')} |")
            continue
        note = p.get("source", "Q01e measured on A10G")
        if "TENT" in name:
            note += f"；bs=32 单步 P50={p.get('batch32_step_p50_ms',0):.2f} ms / P95={p.get('batch32_step_p95_ms',0):.2f} ms，batch=1 N/A"
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            name, fnum(p.get("params_m"), 4), fnum(p.get("flops_g"), 4),
            "—" if p.get("forward_calls_per_tile") is None else p.get("forward_calls_per_tile"),
            fnum(lat.get("p50"), 2), fnum(lat.get("p95"), 2),
            fnum(p.get("throughput_batch32_tiles_per_s"), 1),
            fnum(p.get("peak_vram_allocated_mb"), 1), fnum(p.get("peak_vram_reserved_mb"), 1), note))
    L.append("")
    L.append("说明：")
    L.append("- **Cloud-JSD (E03)** 与 **MT-sup (E04)** 推理与 ForestUNet 完全相同（单次前向、共享 BN），E03/E04 权重位于已关机的 B/C 机 NVMe，未在 A 机重复保存；因此其效率采用同一 ForestUNet 参考行（A13 权重）测量；DualSup / DualSup-Matched (E05/E06) 同。")
    L.append("- **TSViT-A / TSViT-DualSup / TSViT-CAC-LN (E07–E09)** 共享同一 `TSViTSeasonDense patch=8` 推理图，表中以 E07 epoch_23 权重在 BF16 autocast 下测量；E07 checkpoint SHA `2d6e7fe4…`。")
    L.append("- **TENT-Episodic-PostUpdate (E13)** 复用 Q01b 同机实测（A13，bs=32，2 次前向 + 1 次反向；batch=1 对 episodic batch-stat BN 不适用）；FLOPs 为 2×单次前向，未计 backward。")
    L.append("- **E10/E11** 行直接复用 `ext_v31_ocm_r/latency_benchmark.json`（同 A10G，预热 20 + 100 瓦片）；OCM 行为 4 次 OCM 检测 + 1 次分割 = 5 次前向调用（神经前向 9 次）。")
    L.append("- **U-TILISE-10B + A (E12)**：`BLOCKED_MISSING_ASSETS`，`A_20k seed13 best.pt` 缺失且 E12 未执行；不编造效率数值。")
    L.append("")
    L.append("## 二、Block A/B/C 验证表汇总（全量 val_19661，Headline forest macro F1，%）")
    L.append("")
    L.append("| Block | 方法 | 预算 | n seeds | S0 | S1 | S2 | S3 | F_cloud | SCG | Planted F1 (F_cloud) |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["block"], r["method"], r["budget"], r["n_seeds"],
            fmt_ms(r["S0_mean_pct"], r["S0_sd_pct"]), fmt_ms(r["S1_mean_pct"], r["S1_sd_pct"]),
            fmt_ms(r["S2_mean_pct"], r["S2_sd_pct"]), fmt_ms(r["S3_mean_pct"], r["S3_sd_pct"]),
            fmt_ms(r["F_cloud_mean_pct"], r["F_cloud_sd_pct"]),
            fmt_ms(r["SCG_mean_pct"], r["SCG_sd_pct"]),
            fmt_ms(r["planted_F_cloud_mean_pct"], r["planted_F_cloud_sd_pct"])))
    L.append("")
    L.append("- 注：legacy `A`/`G`/`CAC*`/`Oracle-R+A` 旧评测无 SCG 汇总，SCG 列留空；`G` 仅有 seed14/15。")
    if e14:
        clean = e14["clean"]; cloud = e14["cloud"]
        L.append("- **E14 PASTIS TENT-Norm（5 折 val，mIoU / macro F1 %，独立表）**：")
        L.append(f"  - clean：BN-only 0-step mIoU {100*clean['bn_only_0step']['miou_mean']:.3f}±{100*clean['bn_only_0step']['miou_sd']:.3f}，macro F1 {100*clean['bn_only_0step']['macro_f1_mean']:.3f}±{100*clean['bn_only_0step']['macro_f1_sd']:.3f}；TENT-Norm post mIoU {100*clean['tent_norm_postupdate']['miou_mean']:.3f}±{100*clean['tent_norm_postupdate']['miou_sd']:.3f}，macro F1 {100*clean['tent_norm_postupdate']['macro_f1_mean']:.3f}±{100*clean['tent_norm_postupdate']['macro_f1_sd']:.3f}。")
        L.append(f"  - cloud：BN-only 0-step mIoU {100*cloud['bn_only_0step']['miou_mean']:.3f}±{100*cloud['bn_only_0step']['miou_sd']:.3f}，macro F1 {100*cloud['bn_only_0step']['macro_f1_mean']:.3f}±{100*cloud['bn_only_0step']['macro_f1_sd']:.3f}；TENT-Norm post mIoU {100*cloud['tent_norm_postupdate']['miou_mean']:.3f}±{100*cloud['tent_norm_postupdate']['miou_sd']:.3f}，macro F1 {100*cloud['tent_norm_postupdate']['macro_f1_mean']:.3f}±{100*cloud['tent_norm_postupdate']['macro_f1_sd']:.3f}。")
    L.append("- **缺失/阻塞**：`E06 DualSup-Matched 20k`（缺 DualSup-20k 权重）与 `E12 U-TILISE-10B + A`（缺 A_20k seed13 权重，未执行）未进入本表。")
    L.append("")
    L.append("## 三、云掩膜四分箱指标（S1+S2+S3 × 3 seeds pooled，V==1）")
    L.append("")
    for metric, title in (("forest_macro_f1", "Forest macro F1 (%)"), ("planted_f1", "Planted F1 (%)")):
        L.append(f"### {title}")
        L.append("")
        L.append("| Block | 方法 | 预算 | n seeds | M ≤ 0.1 | 0.1 < M ≤ 0.5 | 0.5 < M ≤ 0.9 | M > 0.9 |")
        L.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in bsum:
            if r["metric"] != metric:
                continue
            # group by method/budget/block; rows come in bin order? collect per method below instead
        # regroup
        from collections import OrderedDict
        groups = OrderedDict()
        for r in bsum:
            if r["metric"] != metric:
                continue
            key = (r["block"], r["method"], r["budget"], r["n_seeds"])
            groups.setdefault(key, {})[r["bin"]] = (r["mean_pct"], r["sd_pct"])
        bins = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]
        for (block, method, budget, ns), d in groups.items():
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                block, method, budget, ns,
                *[fmt_ms(d.get(b, (None, None))[0], d.get(b, (None, None))[1]) for b in bins]))
        L.append("")
    L.append("- 完整 4 指标（forest_macro_f1 / miou / planted_f1 / planted_iou）× 4 箱 × 每 seed 见 `q01e_binned_summary.csv` 与 `q01e_binned_by_seed.csv`。")
    L.append("")
    L.append("## 四、空间块配对 Bootstrap 95% CI（2,000 次重采样，1,663 空间块）")
    L.append("")
    L.append("协议：对每对方法按同一组空间块（1,663 个 1° 块）有放回重采样 2,000 次（同一重采样同时用于两方法与配对种子），对每个重采样由混淆矩阵求和重算指标；`F_cloud` 为 9 个云场景指标均值，`SCG` 为 3 个 SCG 种子均值；输出 observed effect（pp）与 percentile 95% CI。")
    L.append("")
    for metric in ("forest_macro_f1", "planted_f1"):
        L.append(f"### {metric}（pp）：S0 / F_cloud / SCG")
        L.append("")
        L.append("| 对比 | Block | Scene | 效应 (pp) | 95% CI 下界 | 95% CI 上界 | n seed pairs |")
        L.append("|---|---|---|---:|---:|---:|---:|")
        for r in boot:
            if r["metric"] != metric or r["scene"] not in ("S0", "F_cloud", "SCG"):
                continue
            L.append("| {} | {} | {} | {:+.4f} | {:+.4f} | {:+.4f} | {} |".format(
                r["comparison"], r["block"], r["scene"],
                float(r["observed_effect_pp"]), float(r["ci_low_95_pp"]), float(r["ci_high_95_pp"]),
                r["n_seed_pairs"]))
        L.append("")
    L.append("- 全部场景（S1/S2/S3 亦已计算）与全部 138 行见 `q01e_bootstrap_ci.csv` / `.json`。")
    L.append("- `E11 OCM-R+CAC* − pure CAC*` 与 `E05 DualSup-Matched − pure CAC*` 因旧版 CAC* 评测目录仅含 `eval_summary.json`/`scene_summary.csv`、无 `block_confusions.csv`，无法做空间块配对 bootstrap，已跳过（未编造 CI）。")
    L.append("")
    L.append("## 五、产物清单与合规")
    L.append("")
    L.append("- `q01e_efficiency_benchmark.json` / `q01e_block_c_efficiency.csv`：Block C 效率/FLOPs/显存基准（A 机实测 + E10/E11/Q01b 复用）")
    L.append("- `q01e_block_abc_validation_by_seed.csv` / `q01e_block_abc_summary.csv`：Block A/B/C 验证表（逐 seed 与 mean±SD）")
    L.append("- `q01e_binned_by_seed.csv` / `q01e_binned_summary.csv`：离线真值云掩膜四分箱指标")
    L.append("- `q01e_bootstrap_ci.csv` / `q01e_bootstrap_ci.json`：空间块配对 bootstrap 95% CI（2,000 次）")
    L.append("- `q01e_report.md` / `q01e_report.json`：本报告与机器可读汇总")
    L.append("- 额外补齐：`E07 TSViT-A` 全量 F 评测（`E07/eval/`，选模 epoch 23；原仅有 S0 门禁），使 Block A2 的 TSViT-A 具备完整 S1–S3/SCG、分箱与 block 混淆矩阵。")
    L.append("- 合规：所有输入均为 `validation`（val_19661）且 `official_test_accessed=false`；未访问 `test_20148` 或 PASTIS test；未改任何冻结源码/历史权重。")
    L.append("")
    (Q / "q01e_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    report_json = {
        "task": "Q01e", "title": "Block C efficiency + mask-binned metrics + spatial-block paired bootstrap 95% CI",
        "generated_utc": bench["meta"]["generated_utc"], "hostname": bench["meta"]["hostname"],
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False, "pastis_test_accessed": False,
        "block_c_efficiency": bench,
        "validation_summary": summary_rows,
        "binned_summary_rows": len(bsum),
        "bootstrap": {"n_boot": 2000, "n_blocks": 1663, "boot_seed": 20261219, "n_rows": len(boot)},
        "missing_or_blocked": {
            "E06": "DualSup-Matched 20k: DualSup-20k weights missing; not run",
            "E12": "U-TILISE-10B + A: A_20k seed13 best.pt missing and E12 not run; Block C row BLOCKED_MISSING_ASSETS",
            "legacy_CACstar_block_confusions": "legacy CAC* eval lacks block_confusions.csv; E11−pure CAC* and E05−pure CAC* bootstrap CI skipped",
        },
        "additional_completed": "E07 TSViT-A full F evaluation (epoch 23) on val_19661",
        "aggregation_meta": agg_meta,
    }
    (Q / "q01e_report.json").write_text(json.dumps(report_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Q01E_REPORT_WRITTEN", Q / "q01e_report.md", Q / "q01e_report.json")


if __name__ == "__main__":
    main()
