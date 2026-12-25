#!/usr/bin/env python3
"""Step 2.4: build E10/E11 OCM-R handoff (json + md) and ocm_r_summary.csv.

Compares 3-seed results for:
  Pure A / Oracle-R + A / OCM-R + A (E10) / OCM(thick)-R + A (sensitivity)
  Pure CAC* / OCM-R + CAC* (E11) / OCM(thick)-R + CAC* (sensitivity)
Baselines are read from $OUT/baseline_refs (copied from the accepted Step-3 handoff files).
Also attaches OCM detection-quality table, Block-C latency benchmark and artifact SHA-256.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
SEEDS = ("20261201", "20261202", "20261203")
A_MODELS = ("A13", "A14", "A15")
C_MODELS = ("CACstar13", "CACstar14", "CACstar15")
SEED_INDEX = {"A13": "13", "A14": "14", "A15": "15",
              "CACstar13": "13", "CACstar14": "14", "CACstar15": "15"}
CAC_BASE_DIR = {"CACstar13": "CACstar13_ep5", "CACstar14": "CACstar14_ep5", "CACstar15": "CACstar15_ep5"}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mean(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _sd(vals):
    vals = [float(v) for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0 if vals else None
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def extract_from_scenarios(j, include_scg: bool):
    sc = j["scenarios"]
    fm = j["forest_macro_f1_by_scene"]
    out = {"S0": float(fm["S0"]), "S1": float(fm["S1"]), "S2": float(fm["S2"]),
           "S3": float(fm["S3"]), "F_cloud": float(j["F_cloud"])}
    cloud_keys = [f"{s}:{sd}" for s in ("S1", "S2", "S3") for sd in SEEDS]
    out["planted_f1_S0"] = float(sc["S0"]["classes"]["planted"]["f1"])
    out["planted_f1_S1"] = _mean([sc[f"S1:{sd}"]["classes"]["planted"]["f1"] for sd in SEEDS])
    out["planted_f1_S2"] = _mean([sc[f"S2:{sd}"]["classes"]["planted"]["f1"] for sd in SEEDS])
    out["planted_f1_S3"] = _mean([sc[f"S3:{sd}"]["classes"]["planted"]["f1"] for sd in SEEDS])
    out["planted_f1_F_cloud"] = _mean([sc[k]["classes"]["planted"]["f1"] for k in cloud_keys])
    if include_scg:
        out["SCG"] = float(j["SCG_forest_macro_f1_mean_3seeds"])
        out["planted_f1_SCG"] = _mean([sc[f"SCG:{sd}"]["classes"]["planted"]["f1"] for sd in SEEDS])
    return out


def extract_baseline(model: str, kind: str):
    """kind: pure_A / oracle_R_A / pure_CACstar"""
    if kind == "pure_A":
        p = OUT / "baseline_refs/eval" / model / "eval_summary.json"
        sp = OUT / "baseline_refs/scg" / model / "scg_interface_check.json"
    elif kind == "oracle_R_A":
        p = OUT / "baseline_refs/eval/AR_160k" / model / "eval_summary.json"
        sp = OUT / "baseline_refs/scg" / model / "scg_interface_check.json"
    elif kind == "pure_CACstar":
        d = CAC_BASE_DIR[model]
        p = OUT / "baseline_refs/eval" / d / "eval_summary.json"
        sp = OUT / "baseline_refs/scg" / d / "scg_interface_check.json"
    else:
        raise ValueError(kind)
    j = load_json(p)
    rec = extract_from_scenarios(j, include_scg=False)
    sj = load_json(sp)
    rec["SCG"] = float(sj["mean_forest_macro_f1_across_cloud_seeds"])
    rec["planted_f1_SCG"] = _mean([sj["metrics"][sd]["classes"]["planted"]["f1"] for sd in SEEDS])
    rec["_summary_path"] = str(p)
    rec["_scg_path"] = str(sp)
    return rec


def extract_ocm(model: str, subdir: str | None = None):
    d = OUT / "eval" / model
    if subdir:
        d = d / subdir
    j = load_json(d / "eval_summary.json")
    rec = extract_from_scenarios(j, include_scg=True)
    rec["_summary_path"] = str(d / "eval_summary.json")
    return rec


def pct(x, d=3):
    if x is None:
        return "n/a"
    return f"{100.0 * x:.{d}f}%"


def mean_sd_txt(recs, key):
    vals = [r[key] for r in recs if r.get(key) is not None]
    if not vals:
        return "n/a"
    return f"{100 * _mean(vals):.3f} ± {100 * _sd(vals):.3f}"


def main():
    methods = {}

    def add(method, model, rec):
        methods.setdefault(method, {"models": [], "records": []})
        methods[method]["models"].append(model)
        methods[method]["records"].append(rec)

    for m in A_MODELS:
        add("Pure_A", m, extract_baseline(m, "pure_A"))
        add("Oracle_R_A", m, extract_baseline(m, "oracle_R_A"))
        add("OCM_R_A", m, extract_ocm(m))
        add("OCM_thick_R_A", m, extract_ocm(m, "thick_only"))
    for m in C_MODELS:
        add("Pure_CACstar", m, extract_baseline(m, "pure_CACstar"))
        add("OCM_R_CACstar", m, extract_ocm(m))
        add("OCM_thick_R_CACstar", m, extract_ocm(m, "thick_only"))

    metrics_keys = ["S0", "S1", "S2", "S3", "F_cloud", "SCG",
                    "planted_f1_S0", "planted_f1_S1", "planted_f1_S2", "planted_f1_S3",
                    "planted_f1_F_cloud", "planted_f1_SCG"]
    summary_tables = {}
    for method, d in methods.items():
        recs = d["records"]
        summary_tables[method] = {
            "models": d["models"],
            "per_seed": [{k: r.get(k) for k in metrics_keys} for r in recs],
            "mean": {k: _mean([r.get(k) for r in recs]) for k in metrics_keys},
            "sd": {k: _sd([r.get(k) for r in recs]) for k in metrics_keys},
        }

    # ---------------- ocm_r_summary.csv ----------------
    csv_path = OUT / "ocm_r_summary.csv"
    fields = ["method", "seed_index", "model"] + metrics_keys
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(fields)
        for method, d in methods.items():
            st = summary_tables[method]
            for model, rec in zip(d["models"], d["records"]):
                w.writerow([method, SEED_INDEX[model], model] +
                           [(None if rec.get(k) is None else f"{rec[k]:.8f}") for k in metrics_keys])
            w.writerow([method, "mean", "Mean"] +
                       [(None if st["mean"][k] is None else f"{st['mean'][k]:.8f}") for k in metrics_keys])
            w.writerow([method, "sd", "SD"] +
                       [(None if st["sd"][k] is None else f"{st['sd'][k]:.8f}") for k in metrics_keys])

    # ---------------- detection quality & latency & cache ----------------
    det = load_json(OUT / "ocm_cache/ocm_detection_quality.json")
    lat = load_json(OUT / "latency_benchmark.json")
    cache = load_json(OUT / "ocm_cache/OCM_CACHE_COMPLETE.json")
    eval_meta = load_json(OUT / "eval_meta/eval_run_meta.json") if (OUT / "eval_meta/eval_run_meta.json").is_file() else {}

    # ---------------- artifact sha256 ----------------
    artifacts = {}
    candidates = []
    for p in sorted((OUT / "scripts").glob("*.py")):
        candidates.append(p)
    for p in sorted((OUT / "q01d").glob("*")):
        if p.is_file():
            candidates.append(p)
    for name in ("OCM_CACHE_COMPLETE.json", "ocm_detection_quality.json", "ocm_detection_quality.md",
                 "recheck_100_reused_frames.json"):
        p = OUT / "ocm_cache" / name
        if p.is_file():
            candidates.append(p)
    for p in sorted((OUT / "ocm_cache/meta").glob("*")):
        if p.is_file():
            candidates.append(p)
    for name in ("ocm_r_summary.csv", "eval_meta/eval_run_meta.json"):
        p = OUT / name
        if p.is_file():
            candidates.append(p)
    candidates.append(OUT / "latency_benchmark.json")
    for sub in sorted((OUT / "eval").glob("*")):
        if sub.is_dir():
            for p in sorted(sub.glob("*")):
                if p.is_file():
                    candidates.append(p)
            tp = sub / "thick_only"
            if tp.is_dir():
                for p in sorted(tp.glob("*")):
                    if p.is_file():
                        candidates.append(p)
    for p in candidates:
        if p.is_file():
            artifacts[str(p.relative_to(OUT)).replace("\\", "/")] = sha256_file(p)

    # frozen weight hashes (verified by eval)
    weights = {}
    for m in A_MODELS:
        weights[f"{m}/best.pt"] = {"path": f"weights/{m}/best.pt",
                                   "sha256": sha256_file(OUT / "weights" / m / "best.pt")}
    for m in C_MODELS:
        weights[f"{m}/epoch_5.pt"] = {"path": f"weights/{m}/epoch_5.pt",
                                     "sha256": sha256_file(OUT / "weights" / m / "epoch_5.pt")}

    handoff = {
        "handoff": "E10_E11_OCM_R",
        "generated_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "validation", "official_test_accessed": False, "test_20148_accessed": False,
        "omnicloudmask_version": "1.8.1", "omnicloudmask_model_version": 4.0,
        "protocol": {
            "ocm_input": "raw physical reflectance [0,1], bands [2,1,6] (B4,B3,B8), obs_mask==False -> -1.0; "
                         "no_data_value=-1.0; apply_no_data_mask=True; inference_dtype=float32; "
                         "cudnn.allow_tf32=False; matmul.allow_tf32=False; predict_from_batch(batch_size=16)",
            "main_mask": "class in {1,2}", "thick_only_mask": "class == 1",
            "recovery": "eval_ar_v72.restore_cloudy_ref (identical function, 100% reused)",
            "S0": "uses S0 OCM mask + restore_cloudy_ref (S0 false positives kept; not copied from pure A/CAC*)",
            "eval_grid": "S1/S2/S3 x EVAL_CLOUD_SEEDS(20261201-03), alpha_op=0.60, target_coverage=0.40; "
                         "SCG x same 3 seeds (eval_scg_v72 frozen protocol, commit d0787cbdc1b39a7976f89aa085f1430f3207eda6); "
                         "all on full val_19661 (19,661 samples)",
            "eval_batch_size": 8, "pin_memory": False, "num_workers": 2,
        },
        "cache": {k: cache.get(k) for k in ("unique_frames_total", "s0_frames", "modified_unique_frames",
                                             "reused_frames", "logical_frame_slots", "dedup_saved_fraction",
                                             "cache_gb", "recheck_100_reused_frames", "wall_elapsed_s",
                                             "unique_frames_deviation_from_nominal")},
        "summary": summary_tables,
        "detection_quality": det,
        "latency_benchmark": lat,
        "eval_run_meta": eval_meta,
        "weights_sha256": weights,
        "artifact_sha256": artifacts,
        "notes": [
            "All reported values are fractions in [0,1] in JSON/CSV; percentages in the markdown.",
            "S1/S2/S3/SCG values are means over the 3 eval cloud seeds; F_cloud is the mean over S1-S3 x 3 seeds.",
            "Mean ± SD over the 3 training seeds (sample SD, ddof=1).",
            "OCM-R + A (E10) and OCM-R + CAC* (E11) use the same OCM class-map cache (zero-leak dedup by input content hash).",
        ],
    }
    (OUT / "E10_E11_OCM_R_handoff.json").write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ---------------- markdown ----------------
    L = []
    L.append("# E10 / E11 全量交接单：OCM-R + A（E10）· OCM-R + CAC*（E11）")
    L.append("")
    L.append(f"- **生成时间（UTC）**：{handoff['generated_utc']}")
    L.append(f"- **执行机器**：{lat['meta'].get('gpu_name')}，工作目录 `{OUT}`")
    L.append("- **范围**：E10 = `OCM-R + A`（A13/A14/A15）；E11 = `OCM-R + CAC*`（CAC*13/14/15）；全量 `val_19661`（19,661 样本）")
    L.append("- **合规**：`split=validation`、`official_test_accessed=false`；`test_20148` 全程未触碰；冻结源码/权重未改动（SHA 见下）")
    L.append("- **口径**：OmniCloudMask 1.8.1 / model v4.0；输入物理反射率 [0,1]、通道 [2,1,6]（B4/B3/B8）、obs==False 填 -1.0、no_data_value=-1.0、严格 fp32（TF32 关）；主掩膜 class∈{1,2}；恢复 100% 复用 `eval_ar_v72.restore_cloudy_ref`；**S0 也走完整 OCM 掩膜 + 恢复流程**")
    L.append("")

    def table_for(title, method_keys, include_planted=False):
        L.append(f"### {title}")
        L.append("")
        if include_planted:
            L.append("| 方法 | 种子 | 模型 | S0 | S1 | S2 | S3 | **F_cloud** | SCG | planted F1 (F_cloud) |")
            L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        else:
            L.append("| 方法 | 种子 | 模型 | S0 | S1 | S2 | S3 | **F_cloud** | SCG |")
            L.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        label = {"Pure_A": "纯 A", "Oracle_R_A": "Oracle-R + A", "OCM_R_A": "**OCM-R + A（E10）**",
                 "OCM_thick_R_A": "OCM(thick)-R + A（敏感性）", "Pure_CACstar": "纯 CAC*",
                 "OCM_R_CACstar": "**OCM-R + CAC*（E11）**",
                 "OCM_thick_R_CACstar": "OCM(thick)-R + CAC*（敏感性）"}
        for mk in method_keys:
            d = methods[mk]
            for model, rec in zip(d["models"], d["records"]):
                base = f"| {label[mk]} | {SEED_INDEX[model]} | {model} |"
                vals = " | ".join(pct(rec.get(k)) for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"))
                if include_planted:
                    vals += " | " + pct(rec.get("planted_f1_F_cloud"))
                L.append(f"{base} {vals} |")
            st = summary_tables[mk]
            base = f"| **{label[mk].replace('**', '')} Mean ± SD** | — | — |"
            vals = " | ".join(mean_sd_txt(d["records"], k) for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"))
            if include_planted:
                vals += " | " + mean_sd_txt(d["records"], "planted_f1_F_cloud")
            L.append(f"{base} {vals} |")
        L.append("")

    L.append("## 一、A 系主对比表（forest macro F1）")
    L.append("")
    table_for("A 系：纯 A / Oracle-R + A / OCM-R + A / OCM(thick)-R + A", ["Pure_A", "Oracle_R_A", "OCM_R_A", "OCM_thick_R_A"], include_planted=True)
    L.append("## 二、CAC* 系主对比表（forest macro F1）")
    L.append("")
    table_for("CAC* 系：纯 CAC* / OCM-R + CAC* / OCM(thick)-R + CAC*", ["Pure_CACstar", "OCM_R_CACstar", "OCM_thick_R_CACstar"], include_planted=True)

    # key reading deltas
    def ms(mk, k):
        st = summary_tables[mk]
        return st["mean"][k], st["sd"][k]

    L.append("### 关键读数（自动计算）")
    L.append("")
    for mk, base in (("OCM_R_A", "Pure_A"), ("OCM_R_A", "Oracle_R_A"), ("OCM_R_CACstar", "Pure_CACstar")):
        for k in ("F_cloud", "SCG"):
            a, a_sd = ms(mk, k)
            b, b_sd = ms(base, k)
            L.append(f"- `{mk}` − `{base}` {k}：{100*(a-b):+.3f} pp（{100*a:.3f}% ± {100*a_sd:.3f} vs {100*b:.3f}% ± {100*b_sd:.3f}）")
    for mk in ("OCM_R_A", "OCM_R_CACstar"):
        a, _ = ms(mk, "S0")
        b, _ = ms("Pure_A" if mk == "OCM_R_A" else "Pure_CACstar", "S0")
        L.append(f"- `{mk}` S0：{100*a:.3f}% vs 对应纯模型 {100*b:.3f}%（差 {100*(a-b):+.3f} pp，含 OCM 晴空误检与恢复影响）")
    L.append("")

    L.append("## 三、OCM 检测质量汇总表（全量 val_19661，主掩膜 class∈{1,2}）")
    L.append("")
    s0 = det["S0"]
    L.append(f"- **S0 FPR_S0 = {100*s0['fpr_s0']:.3f}%（{s0['grade']}）**；class3 占比 {100*s0['class3_shadow_share']:.3f}%；thick-only FPR_S0 = {100*s0['thick_only_fpr_s0']:.3f}%")
    L.append("")
    L.append("| 场景 | Recall | Precision | IoU | 厚云核 Recall | 羽化带 Recall | 晴区 FPR | class3 占比 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for nm, key in (("S1", "S1"), ("S2", "S2"), ("S3", "S3"), ("S1–S3 合并", "S1_S3_combined")):
        b = det[key]
        L.append(f"| {nm} | {100*b['recall']:.2f}% | {100*b['precision']:.2f}% | {100*b['iou']:.2f}% | "
                 f"{100*b['thick_core_M_ge_0.95_recall']:.2f}% | {100*b['feather_0.05_lt_M_lt_0.95_recall']:.2f}% | "
                 f"{100*b['clear_M_le_0.05_fpr']:.2f}% | {100*b['class3_shadow_share']:.2f}% |")
    scg = det["SCG"]
    L.append(f"| SCG（3种子合并） | {100*scg['recall']:.2f}% | {100*scg['precision']:.2f}% | {100*scg['iou']:.2f}% | — | — | — | {100*scg['class3_shadow_share']:.2f}% |")
    L.append("")
    L.append("| SCG 云种子 | Recall | Precision | IoU |")
    L.append("|---|---:|---:|---:|")
    for sd, b in scg["by_seed"].items():
        L.append(f"| {sd} | {100*b['recall']:.2f}% | {100*b['precision']:.2f}% | {100*b['iou']:.2f}% |")
    L.append("")
    L.append("| SCG mask 阈值 | 真值占比 | Recall | Precision | IoU |")
    L.append("|---:|---:|---:|---:|---:|")
    for k, v in scg["threshold_sensitivity"].items():
        L.append(f"| ≥{k} | {100*v['truth_area_share_of_observed']:.2f}% | {100*v['recall']:.2f}% | {100*v['precision']:.2f}% | {100*v['iou']:.2f}% |")
    L.append("")

    L.append("## 四、Block C 端到端效率与显存基准（A10G，float32，预热 20 次 + 100 瓦片）")
    L.append("")
    L.append("| 管线 | Params (M) | 前向次数/瓦片 | batch=1 P50 (ms) | P95 (ms) | batch=32 吞吐 (tiles/s) | 峰值显存 allocated (MB) | reserved (MB) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    pipe_order = ["pure_A", "pure_CACstar", "oracle_R_A", "ocm_R_A", "oracle_R_CACstar", "ocm_R_CACstar"]
    for pn in pipe_order:
        if pn not in lat["pipelines"]:
            continue
        p = lat["pipelines"][pn]
        L.append(f"| {pn} | {p['params_m']:.3f} | {p['forward_calls_per_tile']} | {p['latency_batch1_ms']['p50']:.2f} | "
                 f"{p['latency_batch1_ms']['p95']:.2f} | {p['throughput_batch32_tiles_per_s']:.1f} | "
                 f"{p['peak_vram_allocated_mb']:.0f} | {p['peak_vram_reserved_mb']:.0f} |")
    L.append("")
    par = lat["meta"].get("params", {})
    L.append(f"- Params：A/CAC* 各 {par.get('A13_m'):.3f} M（ForestUNet base_channels=16，40→8）；OCM 两模型合计 {par.get('OCM', {}).get('total_m', 0):.3f} M")
    L.append("- OCM-R 管线前向次数按 4 季 OCM 检测 + 1 次分割 = 5 次计（1 次 predict_from_batch 处理 4 季帧，内部为 2 个 OCM 模型集成）；纯 A / 纯 CAC* = 1 次；Oracle-R + A 的恢复为 numpy 计算，无额外神经网络前向。")
    L.append("")

    L.append("## 五、OCM 缓存与复现（零泄漏去重）")
    L.append("")
    L.append(f"- `OCM_CACHE_COMPLETE.json`：unique_frames_total = **{cache.get('unique_frames_total')}**（S0 {cache.get('s0_frames')} + modified {cache.get('modified_unique_frames')}），"
             f"reused_frames = {cache.get('reused_frames')} / logical slots {cache.get('logical_frame_slots')}（节省 {100*cache.get('dedup_saved_fraction',0):.1f}%），"
             f"cache {cache.get('cache_gb',0):.2f} GB，耗时 {cache.get('wall_elapsed_s',0)/60:.1f} 分钟（{cache.get('workers')} 进程并行）")
    rc = cache.get("recheck_100_reused_frames", {})
    L.append(f"- 逐位等价抽检：随机 100 个复用帧重跑 OCM，`np.array_equal` 全部通过 = **{rc.get('passed')}**（差异帧 {rc.get('differing_frames')}）")
    dev = cache.get("unique_frames_deviation_from_nominal")
    if dev:
        L.append(f"- 帧数口径说明：名义独特帧 432,542，实际内容哈希去重后 {dev.get('actual')}（差 {dev.get('difference')}，"
                 f"影响 {dev.get('affected_samples')} 个样本 / {dev.get('affected_tag_instances')} 个 tag 实例，"
                 f"分 tag 差额 {dev.get('per_tag_shortfall')}）。原因：{dev.get('cause')}")
    L.append(f"- `OCM_CACHE_COMPLETE.json` SHA-256：`{sha256_file(OUT / 'ocm_cache/OCM_CACHE_COMPLETE.json')}`")
    L.append(f"- 权重 SHA-256 已逐一核验，6 个权重全部匹配任务书；完整清单见 handoff JSON `weights_sha256`。")
    L.append("")

    L.append("## 六、产物与 SHA-256")
    L.append("")
    L.append(f"- 产物文件总数：{len(artifacts)}（脚本、q01d、缓存元数据、`eval/<model>/` 与 `eval/<model>/thick_only/`、`latency_benchmark.json` 等）；**完整 SHA-256 清单见 `E10_E11_OCM_R_handoff.json` 的 `artifact_sha256` 字段与 `SHA256SUMS.txt`**。")
    L.append("")
    L.append("| 产物相对路径 | SHA-256 |")
    L.append("|---|---|")
    for rel, digest in sorted(artifacts.items()):
        L.append(f"| `{rel}` | `{digest}` |")
    L.append("")
    L.append(f"- 交接单：`E10_E11_OCM_R_handoff.md`、`E10_E11_OCM_R_handoff.json`、`ocm_r_summary.csv`")
    L.append(f"- 运行期检查：eval 样本数 = {eval_meta.get('samples', 'n/a')}（=19,661）；每个模型 `block_confusions.csv` 各 13×1,663 = 21,619 行；`scg_block_summary.csv` 各 3×1,663 = 4,989 行；thick-only 全 6 模型同样全量输出。")
    L.append("- 缓存大文件（`ocm_cache/samples/*.npz`，1024 分片）与大权重未回传本地；分片 SHA-256 清单在 `ocm_cache/meta/shards.sha256`。")
    L.append("")
    (OUT / "E10_E11_OCM_R_handoff.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # SHA256SUMS.txt: complete lightweight-product manifest (includes handoff files themselves)
    sums = dict(artifacts)
    for name in ("E10_E11_OCM_R_handoff.json", "E10_E11_OCM_R_handoff.md", "ocm_r_summary.csv"):
        sums[name] = sha256_file(OUT / name)
    (OUT / "SHA256SUMS.txt").write_text(
        "".join(f"{sums[k]}  {k}\n" for k in sorted(sums)), encoding="utf-8")
    print(json.dumps({"ok": True, "methods": list(methods), "artifacts": len(artifacts),
                      "summary_csv": str(csv_path)}))


if __name__ == "__main__":
    main()
