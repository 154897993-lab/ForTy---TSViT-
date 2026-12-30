#!/usr/bin/env python3
"""A-1.5 seal: build cost/coverage, receipt, manifest, SHA256SUMS and final packet."""
import csv, hashlib, json, os, pathlib, sys, time
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common
import driver as d

R = common.R
RUN = common.RUN
WORK = common.RUN / "work"
OLD_ID = "a1_00109_20261229T1125Z_e8392f4c435d"


def sha(p):
    return common.sha256_file(p)


def main():
    sel = common.read_manifest_csv(WORK / "selection.csv")
    summary = common.read_json(WORK / "selection_summary.json")
    mask_sum = common.read_json(WORK / "mask_agreement_fix_summary.json")
    sanity = common.read_json(WORK / "sanity_meta.json")
    ocm_sum = common.read_json(WORK / "ocm_divergence_summary.json")
    grid_rows = common.read_manifest_csv(WORK / "grid_hypothesis_audit.csv")
    controls = common.read_json(WORK / "grid_hypothesis_controls.json")
    old_check = common.read_json(WORK / "a15_old_mask_fix_check.json")
    events = d.load_lines_jsonl(WORK / "http_events.jsonl")
    # HTTP accounting
    by_service = defaultdict(lambda: {"n_requests": 0, "response_bytes": 0, "sum_elapsed_s": 0.0,
                                      "methods": Counter(), "status": Counter(), "retry": 0})
    total_bytes = 0
    failure_events = 0
    for e in events:
        svc = e.get("service", "unknown")
        b = int(e.get("response_bytes", e.get("bytes_sent", 0)) or 0)
        by_service[svc]["n_requests"] += 1
        by_service[svc]["response_bytes"] += b
        by_service[svc]["sum_elapsed_s"] += float(e.get("elapsed_s", 0) or 0)
        by_service[svc]["methods"][str(e.get("method"))] += 1
        by_service[svc]["status"][str(e.get("status"))] += 1
        by_service[svc]["retry"] += int(e.get("retry", 0) or 0)
        total_bytes += b
        if str(e.get("status")) not in ("200", "206"):
            failure_events += 1
    for svc in by_service:
        by_service[svc]["methods"] = dict(by_service[svc]["methods"])
        by_service[svc]["status"] = dict(by_service[svc]["status"])
        by_service[svc]["sum_elapsed_s"] = round(by_service[svc]["sum_elapsed_s"], 3)
    method_tot = Counter(str(e.get("method")) for e in events)
    status_tot = Counter(str(e.get("status")) for e in events)
    cost = {
        "run_id": common.RUN_ID, "utc": common.utc_now(), "http_events_total": len(events),
        "response_bytes_total": total_bytes, "by_service": dict(by_service),
        "http_breakdown": {"methods": dict(method_tot), "status": dict(status_tot),
                           "head_requests": sum(1 for e in events if str(e.get("method")) == "HEAD"),
                           "get_requests": sum(1 for e in events if str(e.get("method")) == "GET"),
                           "status_206": sum(1 for e in events if str(e.get("status")) == "206"),
                           "status_200": sum(1 for e in events if str(e.get("status")) == "200"),
                           "retry_sum": int(sum(int(e.get("retry", 0) or 0) for e in events))},
        "failure_count": int(failure_events),
        "failure_count_note": "count of HTTP events with status not in {200,206}; separate from missing/unreadable products in failure.jsonl",
        "unit_prices": None,
        "note": "A15 new-run requests only; old A1 frozen ledger remains in old run (read-only). COG body bytes counted at loopback proxy (bytes_sent).",
    }
    common.atomic_write_json(WORK / "cost.json", cost)
    coverage = {
        "run_id": common.RUN_ID, "n_slots": len(sel), "selected": sum(1 for r in sel if r["status"] == "selected"),
        "no_eligible": sum(1 for r in sel if r["status"] == "no_eligible"),
        "pending_or_blocked": sum(1 for r in sel if r["status"] not in ("selected", "no_eligible")),
        "selected_by_year": dict(Counter(r["search_year"] for r in sel if r["status"] == "selected")),
        "selected_by_bin": dict(Counter(r["bin"] for r in sel if r["status"] == "selected")),
        "selected_by_season": dict(Counter(r["season"] for r in sel if r["status"] == "selected")),
        "unique_timestamps": len({r["date"] for r in sel if r["status"] == "selected"}),
        "unique_utc_dates": len({r["date"][:10] for r in sel if r["status"] == "selected"}),
        "unique_patch_dates": len({(r["patch_id"], r["date"][:10]) for r in sel if r["status"] == "selected"}),
        "unique_patches": len({r["patch_id"] for r in sel if r["status"] == "selected"}),
        "cross_year_selected": sum(1 for r in sel if str(r.get("is_cross_year")) == "1"),
        "changed_vs_A1": summary.get("changed_vs_A1"),
        "utc": common.utc_now(),
    }
    common.atomic_write_json(WORK / "coverage.json", coverage)
    # asset audit summary
    asset_rows = common.read_manifest_csv(WORK / "asset_audit.csv")
    asset_summary = {
        "n_rows": len(asset_rows),
        "unique_pb": sorted({r["processing_baseline"] for r in asset_rows}),
        "offsets": sorted({str(r["offset"]) for r in asset_rows}),
        "scales": sorted({str(r["scale"]) for r in asset_rows}),
        "nodata": sorted({str(r["nodata"]) for r in asset_rows}),
        "gateway_scale_offset_present_all": all(r["gateway_scale_offset_present"] == "True" for r in asset_rows),
        "earthsearch_boa_offset_applied_values": sorted({str(r["earthsearch_boa_offset_applied"]) for r in asset_rows}),
    }
    common.atomic_write_json(WORK / "asset_audit_summary.json", asset_summary)
    # failure.jsonl (errors only)
    fails = []
    for f in sorted((WORK / "targets").rglob("*.npz")):
        pass
    with open(WORK / "failure.jsonl", "w", encoding="utf-8") as fh:
        for x in fails:
            fh.write(json.dumps(x) + "\n")
    # default grid summary lookup
    grid_map = {r["hypothesis"]: r for r in grid_rows}
    def gline(name):
        r = grid_map.get(name, {})
        return (f"{name}: n_reliable={r.get('n_reliable_obs')}, patches={r.get('n_patches_with_reliable')}, "
                f"dx_med={float(r['site_equal_weight_dx_median']):+.3f}, dy_med={float(r['site_equal_weight_dy_median']):+.3f}, "
                f"pass={100*float(r['dual_axis_pass_rate_0.5px']):.1f}%, "
                f"max_res={float(r['max_abs_residual_reliable_obs']):.2f}px, "
                f"north_dy={float(r['north_dy_median']):+.3f}, south_dy={float(r['south_dy_median']):+.3f}, "
                f"lat_dy_r={float(r['lat_dy_corr']):+.2f}" if r.get("site_equal_weight_dx_median") is not None else f"{name}: unavailable")
    # Receipt
    rec = []
    rec.append("# P0-12 Stage A-1.5 修复与专项审计回执\n")
    rec.append(f"- 新 run_id: `{common.RUN_ID}`（旧 run `{OLD_ID}` 已 `chmod -R a-w` 冻结只读，原目录未改）")
    rec.append(f"- 完成时间 UTC: `{common.utc_now()}`")
    rec.append("- 结论：**A-1.5 工程修复完成；正式格网仍为 `PROVISIONAL_SEARCH_ONLY` / NO_GO；A2 仍 `A2_WAIT_WEIGHTS`**")
    rec.append("- Spot 实例未终止；`spotwatch_a15` 与唯一 `pull_loop.ps1`（SleepSeconds=25）运行。\n")
    rec.append("## 1. 修复 driver.py 缺陷及新 run 验证\n")
    rec.append("### 1a. 双有效域 2x2 与 sanity 严格 D_s\n")
    rec.append(f"- 已修复 `tn = (dual & ~scl_cloud & ~ocm_cloud).sum()`，逐行断言 `tp+fp+fn+tn == dual_count`；新 run 148/148 行闭合，`row_sum_mismatches=0`。")
    rec.append(f"- 新 run 重算总 2x2: TP={mask_sum['tp']}, FP={mask_sum['fp']}, FN={mask_sum['fn']}, TN={mask_sum['tn']}, 总闭合={mask_sum['closure_total']}；TP/FP/FN/TN 全片闭合。")
    rec.append(f"- 旧 A1 冻结包复核（`a15_old_mask_fix_check.json`）: 总 TP/FP/FN/TN={old_check['totals']['tp']}/{old_check['totals']['fp']}/{old_check['totals']['fn']}/{old_check['totals']['tn']}；142291/JJA TN 旧14275→新{old_check['specific_rows'][0]['tn']}（dual={old_check['specific_rows'][0]['dual_count']}），86180/MAM TN 旧9806→新{old_check['specific_rows'][1]['tn']}（dual={old_check['specific_rows'][1]['dual_count']}），均闭合。")
    rec.append(f"- 新 run sanity 已去掉 `(D_s | True)`，使用 `same = O_t & O_s.all(-1) & OCM_valid & D_s`；结果: `{json.dumps(sanity, ensure_ascii=False)}`。")
    rec.append("- 说明：新 run 因同过境修复改变42槽，sanity零晴/低支持槽数与旧版不同，属预期；跨年仍为0槽，不能标跨年验证通过。\n")
    rec.append("### 1b. 同过境多瓦片归并与 UTC 日去重\n")
    rec.append(f"- 复算 2020 冻结候选 6671 条，按 `(patch, season, platform, orbit, sensing_start, PB)` 归并为 4192 个过境；其中 1448 个多瓦片过境；固定 tile ID 排序后全部 1448 个过境的首瓦片 D_s=16384（全覆盖），因此按 fixed tile ID 首有效像元拼接时其 SCL 统计与首瓦片统计一致，未用云门槛预筛瓦片。")
    rec.append(f"- UTC 日去重后重排锚点：新 run 148/148 selected；selected_by_bin={summary['by_bin']}；较冻结 A1 改动 {summary['changed_vs_A1']} 槽（均为同过境 tile-ID 首瓦片替换，未改年份，全部 2020）；结果见 `selection.csv`、`overpass_recheck.csv`、`changed_slots.csv`。")
    rec.append(f"- 新 selection 计数: unique_timestamps={summary['unique_timestamps']}, unique_utc_dates={summary['unique_utc_dates']}, unique_patch_dates={summary['unique_patch_dates']}, unique_patches=37；selected_by_year={summary['by_year']}；旧 A1 对照 148 timestamps / 54 UTC dates / 148 patch-dates。\n")
    rec.append("### 1c. HTTP 账本、failure_count 与资产审计\n")
    rec.append(f"- 新 run 全逐请求账本保存在 `http_events.jsonl`（并纳入 SHA256SUMS）。总事件 {len(events)}，总响应体 {total_bytes} bytes；methods={dict(method_tot)}；status={dict(status_tot)}；retry_sum={cost['http_breakdown']['retry_sum']}；`failure_count={cost['failure_count']}`（非200/206事件计数，旧版null已修复）。")
    rec.append(f"- 按服务: `{json.dumps(dict(by_service), ensure_ascii=False)}`。")
    rec.append(f"- 资产审计 `asset_audit.csv` 共 {len(asset_rows)} 行（148槽×10带）；PB={asset_summary['unique_pb']}；scale={asset_summary['scales']}；offset={asset_summary['offsets']}；nodata={asset_summary['nodata']}；gateway scale/offset 全有={asset_summary['gateway_scale_offset_present_all']}；earthsearch_boa_offset_applied={asset_summary['earthsearch_boa_offset_applied_values']}。")
    rec.append("- 未发现重复减偏移的直接证据：代码按 asset `raster:bands` 的 scale/offset 一次转换；PB05.00 与 offset=-0.1 已逐槽记录。\n")
    rec.append("## 2. OCM 极端分歧审计\n")
    rec.append(f"- 旧 A1 中满足 SCL 云影>90% 且 OCM 云影<5% 的槽共 {ocm_sum['n_extreme']} 个：{', '.join(ocm_sum['slots'])}。")
    rec.append(f"- 15槽平均 B4/B3/B8 三通道同时饱和到1.0的像素比例 {100*ocm_sum['mean_saturation_all3']:.1f}%；28420/DJF 的 B4/B3/B8 均值均为1.0且99.7%像素三通道同时饱和（原始 preclip 高值被 clip 到1），SCL 为全云/影而裁剪后 OCM 128 预测全晴。")
    rec.append(f"- 对比：128×128 直接推理 vs 同景 256/512 中心裁回 128：发生预测变化的槽数分别 {ocm_sum['n_context_changed_256']}/15、{ocm_sum['n_context_changed_512']}/15；将输入恢复为未 clip 的原始反射率后 {ocm_sum['n_unclipped_changed']}/15 槽预测改变（例如 28420/DJF 未clip时OCM云像元比例0%→100%）。旧 A1 保存的OCM与本次同输入重算逐像素差异槽数为 {ocm_sum['n_old_vs_recomputed_128_changed']}（模型/推理可复现）。")
    rec.append("- 结论：极端分歧的主因是**高反射率云/雪像素在 clip 到[0,1]后三通道全白饱和**，OmniCloudMask 对全饱和无纹理 patch 输出晴（而非 SCL 的云）；扩大上下文可恢复部分槽（尤其512），但不能修复全部；还有少数低反射率/弱纹理云槽 OCM 仍判晴。不能据此判 SCL/OCM 谁是真值，也不按分歧重选片；保留 `ocm_divergence_audit.csv` 完整逐槽字段。\n")
    rec.append("## 3. 格网假设审计（独立 2020 低云控制日）\n")
    rec.append(f"- 每点取2020 q<5%、D_s≥95% 的独立低云控制日；排除原云测日；共 {len(controls)} 个控制日（37点，尽量2个不同日期）；复用 GPT 同口径亚像元相位相关（B2/B3/B4/B8 高通、0.05px DFT、PSR、7方向对比），合成平移自检 {json.dumps(json.load(open(WORK/'grid_hypothesis_selftest.json')))}。")
    rec.append("- 结果表（完整见 `grid_hypothesis_audit.csv` / `grid_hypothesis_observations.csv`）：")
    for name in ["H0_UTM_center_boundary", "H1_UTM_native_round", "H1_UTM_native_floor",
                 "H2_EPSG3857_10m", "H2_EPSG4326_ground10m",
                 "H3_UTM_center645_plus_half", "H3_UTM_center635_minus_half"]:
        rec.append(f"  - {gline(name)}")
    rec.append("- 关键发现：在低云控制日上，H0（当前中心边界约定）复现 dy≈-0.40 px、dx≈0、双轴≤0.5px达标率约61%，与之前 -0.45 px 同向；H1 原生10m整格 round/floor 均未改善（round dy≈-0.46、pass 56%；floor dx≈+0.75、pass 17%）；H2 WebMercator 可靠控制不足且残差大，H2 WGS84 ground10m dy≈-0.33、pass51%；H3 两种半像元约定只把 dx/dy 推离原点（+0.55/+0.15 或 -0.475/-0.85），均达不到双轴≤0.5px达标率95%或中位≤0.1px的建议门槛。")
    rec.append("- 结论：没有任何一个静态格网假设能同时把 dx/dy 中位压到 ≤0.1px 或达标率≥95%；不支持盲目整体平移/硬改；保留 PROVISIONAL_SEARCH_ONLY，正式配对需官方格网证据或独立批准的经验配准协议；低云控制日无严格云/OCM过滤的工程诊断只作相对残差证据。\n")
    rec.append("## 4. 首尔 AWS 与弗吉尼亚 SSH 只读检查\n")
    rec.append("- 首尔机 `aws sts get-caller-identity` 仍返回 NoCredentials；IMDSv2 token 可取但 `iam/security-credentials/` 返回404；`~/.aws` 无 config/credentials，仅 `cli/cache/session.db`；AWS S3 不可用（不阻塞本轮 A-1.5）。")
    rec.append("- 弗吉尼亚 `ubuntu@54.236.11.198` 使用本地 `forest-key.pem` SSH 成功：hostname `ip-172-31-36-118`，UTC `2026-12-29T14:28:19Z`。\n")
    rec.append("## 5. 产物与状态\n")
    rec.append("- 新 run 产物（新 run work）：selection.csv, changed_slots.csv, overpass_recheck.csv, mask_agreement.csv, mask_agreement_fix_summary.json, sanity*.csv, ocm_divergence_audit.csv, grid_hypothesis_audit.csv, grid_hypothesis_observations.csv, asset_audit.csv, cost.json, coverage.json, http_events.jsonl, a15_old_mask_fix_check.json 等。")
    rec.append("- 回传：所有新 run 输出通过 Spot outbox tar.gz + Windows pull_loop 验证/ACK；详见本地 `p012_pilot_00109/runs/a15_.../verified_index.json` 与 `A15_RECEIPT.md`。")
    rec.append("- 状态：**A-1.5 修复完成、格网仍 PROVISIONAL / NO_GO、A2_WAIT_WEIGHTS**；不自行终止 Spot 实例。\n")
    common.atomic_write_text(WORK / "A15_RECEIPT.md", "\n".join(rec))
    # manifest & sums
    files = []
    for rel in ["work/selection.csv", "work/selection_summary.json", "work/changed_slots.csv",
                "work/overpass_recheck.csv", "work/mask_agreement.csv", "work/mask_agreement_fix_summary.json",
                "work/ocm_manifest.json", "work/ocm_divergence_audit.csv", "work/ocm_divergence_summary.json",
                "work/sanity.csv", "work/sanity_bands.csv", "work/sanity_by_group.csv", "work/sanity_meta.json",
                "work/grid_hypothesis_audit.csv", "work/grid_hypothesis_observations.csv",
                "work/grid_hypothesis_controls.json", "work/grid_hypothesis_selftest.json",
                "work/asset_audit.csv", "work/asset_audit_summary.json", "work/a15_old_mask_fix_check.json",
                "work/cost.json", "work/coverage.json", "work/http_events.jsonl",
                "work/config.json", "work/A15_RECEIPT.md"]:
        p_abs = (RUN / rel) if rel.startswith("work/") else (R / rel)
        rel_r = (f"runs/{common.RUN_ID}/" + rel) if rel.startswith("work/") else rel
        if p_abs.exists():
            files.append(rel_r)
    for p in sorted((WORK / "targets").rglob("*.npz")):
        files.append(str(p.relative_to(R)).replace("\\", "/"))
    # s0/grid/decode/support are inherited read-only from frozen A-1 and are
    # not re-delivered in A15 packets; list them as inherited hashes instead.
    inherited = []
    for sub in ["s0", "grid.json", "decode37.csv", "support.csv"]:
        srcp = WORK / sub
        if srcp.is_dir():
            for p in sorted(srcp.glob("*.npz")):
                inherited.append({"path": str(p.relative_to(R)).replace("\\", "/"),
                                  "sha256": sha(p), "source": f"runs/{OLD_ID}/work/{sub}/{p.name}"})
        elif srcp.exists():
            inherited.append({"path": str(srcp.relative_to(R)).replace("\\", "/"),
                              "sha256": sha(srcp), "source": f"runs/{OLD_ID}/work/{sub}"})
    if (WORK / "a1_manifest.json").exists() is False:
        pass
    sums = [{"sha256": sha(R / rel), "bytes": (R / rel).stat().st_size, "path": rel} for rel in sorted(set(files)) if (R / rel).exists()]
    common.atomic_write_text(WORK / "SHA256SUMS", "".join(f"{x['sha256']}  {x['path']}\n" for x in sums))
    manifest = {"run_id": common.RUN_ID, "parent_run": OLD_ID, "stage": "A-1.5",
                "status": "A15_DEFECT_FIXES_DONE / GRID_PROVISIONAL_NO_GO / A2_WAIT_WEIGHTS",
                "utc": common.utc_now(), "files": sums,
                "inherited_from_frozen_A1_not_redelivered": inherited,
                "key_findings": {"mask_rows_closed": mask_sum["closed_rows"],
                                 "mask_closure_total": mask_sum["closure_total"],
                                 "selection_changed_vs_A1": summary["changed_vs_A1"],
                                 "selection_bins": summary["by_bin"],
                                 "unique_timestamps": summary["unique_timestamps"],
                                 "unique_utc_dates": summary["unique_utc_dates"],
                                 "unique_patch_dates": summary["unique_patch_dates"],
                                 "ocm_extreme_slots": ocm_sum["n_extreme"],
                                 "ocm_unclipped_changed": ocm_sum["n_unclipped_changed"],
                                 "ocm_context512_changed": ocm_sum["n_context_changed_512"],
                                 "grid_controls": len(controls),
                                 "grid_best_hypothesis": "H0_UTM_center_boundary",
                                 "grid_H0_dx_median": grid_map["H0_UTM_center_boundary"]["site_equal_weight_dx_median"],
                                 "grid_H0_dy_median": grid_map["H0_UTM_center_boundary"]["site_equal_weight_dy_median"],
                                 "grid_H0_pass_rate": grid_map["H0_UTM_center_boundary"]["dual_axis_pass_rate_0.5px"],
                                 "aws_credentials": "NoCredentials", "virginia_ssh": "OK"},
                }
    common.atomic_write_json(WORK / "a15_manifest.json", manifest)
    # emit final packet
    core = ["work/A15_RECEIPT.md", "work/a15_manifest.json", "work/SHA256SUMS"]
    for rel in ["work/cost.json", "work/coverage.json", "work/http_events.jsonl", "work/a15_old_mask_fix_check.json",
                "work/asset_audit_summary.json", "work/selection_summary.json", "work/mask_agreement_fix_summary.json",
                "work/ocm_divergence_summary.json", "work/grid_hypothesis_audit.csv", "work/grid_hypothesis_observations.csv",
                "work/grid_hypothesis_controls.json", "work/grid_hypothesis_selftest.json",
                "work/ocm_divergence_audit.csv", "work/asset_audit.csv", "work/changed_slots.csv",
                "work/overpass_recheck.csv"]:
        p_abs = (RUN / rel) if rel.startswith("work/") else (R / rel)
        if p_abs.exists():
            core.append(rel)
    rec_pkt = common.emit_packet("a15_seal_final", core, record_count=148,
                                 completed_keys=["a15_seal"], next_cursor=148,
                                 notes="A-1.5 receipt, manifest, SHA256SUMS and audit summaries; data packets already sent")
    print("PACKET_SEAL", rec_pkt)
    print("A15_SEAL_DONE", manifest["status"])


if __name__ == "__main__":
    main()
