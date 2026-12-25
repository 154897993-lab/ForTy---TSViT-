#!/usr/bin/env python3
"""Q01d add-on (Phase 1): two extra scenarios on the SAME 100 stratified audit tiles.

  1) heavy cloud tier: cloud_haze_v2.apply_eval_scene alpha_op=0.85 (S1/S2/S3,
     eval_seed=20261201, target_coverage=0.40), all 4 seasons through OCM.
  2) third-party SatelliteCloudGenerator clouds: frozen eval_scg_v72.scg_view
     protocol (pinned commit d0787cbd..., SCG_OPTIONS, EVAL_CLOUD_SEEDS), all 4
     seasons through OCM.

Same locked preprocessing / strict-fp32 settings as q01d_ocm_audit.py (imported).
Outputs: $OUT/q01d/q01d_extra_scenarios.json and q01d_extra_scenarios.md
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
for _p in (str(OUT / "repo"), str(OUT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q01d_ocm_audit as qa  # noqa: E402  (applies strict fp32 flags + imports)
import cloud_haze_v2 as cloud  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402

HEAVY_ALPHA = 0.85
SCG_PRIMARY_THRESHOLD = 0.30   # equivalent to cloud_haze M>=0.5 at alpha=0.60 (0.60*0.5)
SCG_EXTRA_THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stats(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    arr = np.asarray(vals)
    return {"n": int(len(arr)), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "min": float(arr.min()), "max": float(arr.max()),
            "p10": float(np.quantile(arr, 0.1)), "p90": float(np.quantile(arr, 0.9))}


def _div(a, b):
    return float(a) / float(b) if b else None


def run_heavy(samples, tiles):
    t0 = time.perf_counter()
    scenes = ("S1", "S2", "S3")
    frames, truth_l, obs_l = [], [], []
    for row in samples:
        sid = int(row["sample_id"])
        tile = tiles[sid]
        O = tile.obs[..., qa.BAND_IDX].all(axis=-1)           # (4,H,W)
        for sc in scenes:
            res = cloud.apply_eval_scene(tile.x_clean, sid, sc, qa.EVAL_SEED,
                                         alpha_op=HEAVY_ALPHA,
                                         target_coverage=qa.TARGET_COV,
                                         obs_mask=tile.obs)
            frames.append(qa.build_ocm_input(res.x_cloud, tile.obs))   # (4,3,H,W)
            truth_l.append(np.asarray(res.soft_mask, dtype=np.float32))
            obs_l.append(O)
    frames = np.concatenate(frames, axis=0).astype(np.float32)       # (1200,3,H,W)
    truth = np.concatenate(truth_l, axis=0).reshape(100, len(scenes), 4, 128, 128)
    O = np.stack(obs_l, axis=0).reshape(100, len(scenes), 4, 128, 128)
    cls = qa.ocm_predict(frames, batch_size=16).reshape(100, len(scenes), 4, 128, 128)
    del frames

    pooled = {}
    per_sample = {}
    total_acc = {"n_o": 0, "truth_pos": 0, "pred_pos": 0, "inter": 0, "union": 0,
                 "tc_n": 0, "tc_hit": 0, "fb_n": 0, "fb_hit": 0, "cl_n": 0, "cl_mhat": 0,
                 "cls": [0, 0, 0, 0]}
    for j, sc in enumerate(scenes):
        c = cls[:, j]; tr = truth[:, j]; ob = O[:, j]
        mhat = np.isin(c, (1, 2))
        pos = (tr >= 0.5) & ob
        mh = mhat & ob
        per = {
            "truth_pos": pos.sum(axis=(1, 2, 3)), "pred_pos": mh.sum(axis=(1, 2, 3)),
            "inter": (mh & pos).sum(axis=(1, 2, 3)), "union": (mh | pos).sum(axis=(1, 2, 3)),
            "n_o": ob.sum(axis=(1, 2, 3)),
        }
        tp = int(per["inter"].sum()); tpn = int(per["truth_pos"].sum())
        pp = int(per["pred_pos"].sum()); un = int(per["union"].sum())
        rec = _div(tp, tpn); prec = _div(tp, pp); iou = _div(tp, un)
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = per["inter"] / per["truth_pos"]; ps = per["inter"] / per["pred_pos"]
        tc = (tr >= 0.95) & ob
        fb = (tr > 0.05) & (tr < 0.95) & ob
        cl = (tr <= 0.05) & ob
        pooled[sc] = {
            "n_pixels": int(ob.sum()), "truth_pos": tpn, "pred_pos": pp, "inter": tp,
            "union": un, "recall": rec, "precision": prec, "iou": iou,
            "recall_pct": None if rec is None else 100 * rec,
            "precision_pct": None if prec is None else 100 * prec,
            "iou_pct": None if iou is None else 100 * iou,
            "grade": qa.grade_recall(rec),
            "recall_per_sample_mean": float(np.nanmean(rs)),
            "recall_per_sample_sd": float(np.nanstd(rs, ddof=1)),
            "thick_core_M_ge_0.95_recall": _div(int((mhat & tc).sum()), int(tc.sum())),
            "feather_0.05_lt_M_lt_0.95_recall": _div(int((mhat & fb).sum()), int(fb.sum())),
            "clear_M_le_0.05_fpr": _div(int((mhat & cl).sum()), int(cl.sum())),
            "class3_shadow_share": _div(int(((c == 3) & ob).sum()), int(ob.sum())),
            "class_share": {str(k): _div(int(((c == k) & ob).sum()), int(ob.sum())) for k in range(4)},
        }
        arr = rs[~np.isnan(rs)] if hasattr(rs, "__len__") else np.asarray([])
        per_sample[sc] = {
            "recall": _stats(rs),
            "precision": _stats(ps),
            "recall_grade_counts": {
                "green": int((arr >= 0.75).sum()),
                "yellow": int(((arr >= 0.55) & (arr < 0.75)).sum()),
                "red": int((arr < 0.55).sum())},
            "samples_recall_lt_0.02": int((arr < 0.02).sum()),
        }
        total_acc["n_o"] += int(ob.sum()); total_acc["truth_pos"] += tpn
        total_acc["pred_pos"] += pp; total_acc["inter"] += tp; total_acc["union"] += un
        total_acc["tc_n"] += int(tc.sum()); total_acc["tc_hit"] += int((mhat & tc).sum())
        total_acc["fb_n"] += int(fb.sum()); total_acc["fb_hit"] += int((mhat & fb).sum())
        total_acc["cl_n"] += int(cl.sum()); total_acc["cl_mhat"] += int((mhat & cl).sum())
        for k in range(4):
            total_acc["cls"][k] += int(((c == k) & ob).sum())

    combined = {
        "recall": _div(total_acc["inter"], total_acc["truth_pos"]),
        "precision": _div(total_acc["inter"], total_acc["pred_pos"]),
        "iou": _div(total_acc["inter"], total_acc["union"]),
        "grade": qa.grade_recall(_div(total_acc["inter"], total_acc["truth_pos"])),
        "thick_core_M_ge_0.95_recall": _div(total_acc["tc_hit"], total_acc["tc_n"]),
        "feather_0.05_lt_M_lt_0.95_recall": _div(total_acc["fb_hit"], total_acc["fb_n"]),
        "clear_M_le_0.05_fpr": _div(total_acc["cl_mhat"], total_acc["cl_n"]),
        "class3_shadow_share": _div(total_acc["cls"][3], total_acc["n_o"]),
        "class_share": {str(k): _div(total_acc["cls"][k], total_acc["n_o"]) for k in range(4)},
        "recall_mean_of_scenes": float(np.mean([pooled[s]["recall"] for s in scenes])),
        "precision_mean_of_scenes": float(np.mean([pooled[s]["precision"] for s in scenes])),
        "iou_mean_of_scenes": float(np.mean([pooled[s]["iou"] for s in scenes])),
    }
    return {
        "protocol": {
            "alpha_op": HEAVY_ALPHA, "target_coverage": qa.TARGET_COV,
            "eval_seed": qa.EVAL_SEED, "scenes": list(scenes), "seasons_per_scene": 4,
            "total_frames": 1200, "truth_cloud_threshold": "M >= 0.5",
            "main_mask": "ocm_class in {1,2}",
            "evaluation_mask": "O == 1 (all 3 OCM bands observed)",
            "note": "Only alpha_op changed vs the Phase-1 main audit (0.60 -> 0.85); "
                    "scene geometry/eval_seed/target_coverage unchanged.",
        },
        "S1": pooled["S1"], "S2": pooled["S2"], "S3": pooled["S3"],
        "S1_S3_combined": combined,
        "per_sample_summary": per_sample,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_scg(samples, tiles):
    t0 = time.perf_counter()
    add_cloud, version = scgmod.load_scg()
    if scgmod.SCG_COMMIT != "d0787cbdc1b39a7976f89aa085f1430f3207eda6":
        raise ValueError("Unexpected SCG commit constant")
    seeds = list(cloud.EVAL_CLOUD_SEEDS)
    frames, truth_l, obs_l = [], [], []
    channel_spread_max = 0.0
    seasons_used = {}
    for row in samples:
        sid = int(row["sample_id"])
        tile = tiles[sid]
        O = tile.obs[..., qa.BAND_IDX].all(axis=-1)
        for seed in seeds:
            y, season, mask = scgmod.scg_view(add_cloud, tile.x_clean, tile.obs, sid, seed)
            m = np.asarray(mask, dtype=np.float32)                 # [10,H,W]
            channel_spread_max = max(channel_spread_max, float(np.abs(m - m[0:1]).max()))
            m2d = m.mean(axis=0)                                   # channels identical -> mean == any
            tm = np.zeros((4, 128, 128), dtype=np.float32)
            tm[season] = m2d
            frames.append(qa.build_ocm_input(y, tile.obs))         # (4,3,H,W)
            truth_l.append(tm)
            obs_l.append(O)
            seasons_used[str(seed)] = seasons_used.get(str(seed), {})
            seasons_used[str(seed)][str(season)] = seasons_used[str(seed)].get(str(season), 0) + 1
    frames = np.concatenate(frames, axis=0).astype(np.float32)     # (1200,3,H,W)
    truth = np.stack(truth_l, axis=0).reshape(100, len(seeds), 4, 128, 128)
    O = np.stack(obs_l, axis=0).reshape(100, len(seeds), 4, 128, 128)
    cls = qa.ocm_predict(frames, batch_size=16).reshape(100, len(seeds), 4, 128, 128)
    del frames
    mhat = np.isin(cls, (1, 2))

    def metrics_for(mask_arr, ob, th, mhat_arr):
        pos = (mask_arr >= th) & ob
        mh = mhat_arr & ob
        inter = int((mh & pos).sum()); tpn = int(pos.sum()); pp = int(mh.sum())
        union = int((mh | pos).sum())
        return {"truth_pos": tpn, "pred_pos": pp, "inter": inter, "union": union,
                "recall": _div(inter, tpn), "precision": _div(inter, pp), "iou": _div(inter, union),
                "n_o": int(ob.sum())}

    by_seed = {}
    for si, seed in enumerate(seeds):
        mm = metrics_for(truth[:, si], O[:, si], SCG_PRIMARY_THRESHOLD, mhat[:, si])
        mm["grade"] = qa.grade_recall(mm["recall"])
        # per-sample stats at primary threshold
        pos = (truth[:, si] >= SCG_PRIMARY_THRESHOLD) & O[:, si]
        mh = mhat[:, si] & O[:, si]
        tp = (mh & pos).sum(axis=(1, 2, 3)); tpn = pos.sum(axis=(1, 2, 3)); pp = mh.sum(axis=(1, 2, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = tp / tpn; ps = tp / pp
        mm["recall_per_sample_mean"] = float(np.nanmean(rs))
        mm["recall_per_sample_sd"] = float(np.nanstd(rs, ddof=1))
        mm["class3_shadow_share"] = _div(int(((cls[:, si] == 3) & O[:, si]).sum()), int(O[:, si].sum()))
        mm["class_share"] = {str(k): _div(int(((cls[:, si] == k) & O[:, si]).sum()), int(O[:, si].sum()))
                             for k in range(4)}
        by_seed[str(seed)] = mm

    # pooled over all 3 seeds (mask arrays flattened across seeds)
    pos_all = (truth >= SCG_PRIMARY_THRESHOLD) & O
    mh_all = mhat & O
    tp_all = int((mh_all & pos_all).sum()); tpn_all = int(pos_all.sum())
    pp_all = int(mh_all.sum()); union_all = int((mh_all | pos_all).sum())
    pooled = {
        "threshold_primary": SCG_PRIMARY_THRESHOLD,
        "threshold_rationale": "SCG cloud mask is opacity in [0, max_lvl=0.60]; 0.30 = 0.60*0.5 "
                               "equals cloud_haze effective opacity alpha_op*M at alpha=0.60, M=0.5",
        "n_pixels": int(O.sum()), "truth_pos": tpn_all, "pred_pos": pp_all, "inter": tp_all,
        "union": union_all,
        "recall": _div(tp_all, tpn_all), "precision": _div(tp_all, pp_all),
        "iou": _div(tp_all, union_all),
        "recall_pct": None if tpn_all == 0 else 100 * tp_all / tpn_all,
        "precision_pct": None if pp_all == 0 else 100 * tp_all / pp_all,
        "iou_pct": None if union_all == 0 else 100 * tp_all / union_all,
        "grade": qa.grade_recall(_div(tp_all, tpn_all)),
        "class3_shadow_share": _div(int(((cls == 3) & O).sum()), int(O.sum())),
        "class_share": {str(k): _div(int(((cls == k) & O).sum()), int(O.sum())) for k in range(4)},
    }
    # per-sample stats pooled over seeds+seasons
    tp_s = (mh_all & pos_all).sum(axis=(1, 2, 3, 4)); pos_s = pos_all.sum(axis=(1, 2, 3, 4))
    pp_s = mh_all.sum(axis=(1, 2, 3, 4)); un_s = (mh_all | pos_all).sum(axis=(1, 2, 3, 4))
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = tp_s / pos_s; ps = tp_s / pp_s; ious = tp_s / un_s
    arr = rs[~np.isnan(rs)]
    per_sample = {
        "recall": _stats(rs), "precision": _stats(ps), "iou": _stats(ious),
        "recall_grade_counts": {"green": int((arr >= 0.75).sum()),
                                "yellow": int(((arr >= 0.55) & (arr < 0.75)).sum()),
                                "red": int((arr < 0.55).sum())},
        "samples_recall_lt_0.02": int((arr < 0.02).sum()),
    }
    sens = {}
    for th in SCG_EXTRA_THRESHOLDS:
        pos = (truth >= th) & O
        mh = mh_all
        inter = int((mh & pos).sum()); tpn = int(pos.sum()); pp = int(mh.sum())
        union = int((mh | pos).sum())
        sens[f"{th:.2f}"] = {"truth_pos": tpn, "truth_area_share_of_observed": _div(tpn, int(O.sum())),
                             "recall": _div(inter, tpn), "precision": _div(inter, pp),
                             "iou": _div(inter, union)}

    # replay determinism check (one sample/seed) per frozen eval_scg_v72 protocol
    row = samples[0]; sid = int(row["sample_id"]); tile = tiles[sid]
    y1, s1, m1 = scgmod.scg_view(add_cloud, tile.x_clean, tile.obs, sid, seeds[0])
    y2, s2, m2 = scgmod.scg_view(add_cloud, tile.x_clean, tile.obs, sid, seeds[0])
    replay_ok = bool(s1 == s2 and np.array_equal(y1, y2) and np.array_equal(m1, m2))

    return {
        "protocol": {
            "scg_version": version, "scg_commit": scgmod.SCG_COMMIT,
            "scg_options": scgmod.SCG_OPTIONS,
            "cloud_seeds": seeds,
            "season_rule": "eval_scg_v72.scg_view: season = derived_seed('scg_season', seed, sid) % 4; "
                           "perlin seeded by derived_seed('scg_perlin', seed, sid, season)",
            "truth_cloud": "SCG channel-wise cloud (opacity) mask returned by add_cloud(return_cloud=True); "
                           "verified identical across 10 channels; primary threshold >= 0.30",
            "main_mask": "ocm_class in {1,2}", "evaluation_mask": "O == 1",
            "frames": 1200, "samples": 100, "seeds": len(seeds),
            "seasons_used_by_seed": seasons_used,
            "mask_channel_spread_max": channel_spread_max,
            "replay_deterministic": replay_ok,
        },
        "by_seed": by_seed,
        "pooled_all_seeds": pooled,
        "threshold_sensitivity_pooled": sens,
        "per_sample_summary_pooled": per_sample,
        "elapsed_s": time.perf_counter() - t0,
    }


def pct(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def main():
    t_all = time.perf_counter()
    samples = qa.stratified_sample(qa.TRAIN_MANIFEST)
    tiles = qa.load_tiles(samples)
    heavy = run_heavy(samples, tiles)
    scg = run_scg(samples, tiles)

    # baseline numbers copied from the main Q01d report for side-by-side display
    baseline = {"FPR_S0": 0.03184596212866134, "S1_recall": 0.21475420471818193,
                "S2_recall": 0.21801599113643852, "S3_recall": 0.23210099091291142,
                "S1_S3_mean_recall": 0.22142675434634693}

    result = {
        "meta": {
            "task": "Q01d add-on: heavy alpha_op=0.85 + third-party SCG clouds on the same 100 audit tiles",
            "generated_utc": utcnow(),
            "split": "validation", "official_test_accessed": False,
            "test_20148_accessed": False,
            "samples": 100, "sampling_seed": qa.SEED,
            "sampling": "same stratified 100 train_20k tiles as q01d_report.json (seed 20261216)",
            "omnicloudmask_version": "1.8.1", "locked_preprocessing": "same as q01d_report.json locked_preprocessing",
            "strict_fp32_tf32_disabled": True,
            "elapsed_s": time.perf_counter() - t_all,
        },
        "heavy_alpha_0.85": heavy,
        "scg_clouds": scg,
        "baseline_alpha_0.60": baseline,
    }
    qdir = qa.QDIR
    (qdir / "q01d_extra_scenarios.json").write_text(
        json.dumps(qa.to_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    # markdown
    L = []
    L.append("# Q01d 加测：重云档 α_op=0.85 与第三方 SCG 生成云（同 100 张审计图）")
    L.append("")
    L.append(f"- 生成时间（UTC）：{result['meta']['generated_utc']}；样本 = q01d 主审计同批 100 张（seed 20261216）")
    L.append("- 口径与主审计完全一致：锁定的 [2,1,6] 物理反射率输入、sentinel -1.0、严格 fp32（TF32 关）、M_hat=class∈{1,2}、统计区域 O==1")
    L.append("- split=validation，official_test_accessed=false")
    L.append("")
    L.append("## 1) 重云档 α_op = 0.85（S1/S2/S3，eval_seed=20261201，target_coverage=0.40，真值云 M≥0.5）")
    L.append("")
    L.append("| 场景 | Recall | Precision | IoU | Recall 灯号 |")
    L.append("|---|---:|---:|---:|---|")
    for sc in ("S1", "S2", "S3"):
        b = heavy[sc]
        L.append(f"| {sc} | {pct(b['recall'])} | {pct(b['precision'])} | {pct(b['iou'])} | **{b['grade']}** |")
    cb = heavy["S1_S3_combined"]
    L.append(f"| S1–S3 合并 | {pct(cb['recall'])} | {pct(cb['precision'])} | {pct(cb['iou'])} | {cb['grade']} |")
    L.append("")
    L.append(f"- S1–S3 合并细项：厚云核 M≥0.95 Recall {pct(cb['thick_core_M_ge_0.95_recall'])}；羽化带 0.05<M<0.95 Recall {pct(cb['feather_0.05_lt_M_lt_0.95_recall'])}；晴区 M≤0.05 FPR {pct(cb['clear_M_le_0.05_fpr'])}；class3 占比 {pct(cb['class3_shadow_share'])}")
    for sc in ("S1", "S2", "S3"):
        p = heavy["per_sample_summary"][sc]
        L.append(f"- {sc} 逐样本 Recall：中位 {pct(p['recall']['median'])}，p10–p90 {pct(p['recall']['p10'])}–{pct(p['recall']['p90'])}，绿/黄/红={p['recall_grade_counts']['green']}/{p['recall_grade_counts']['yellow']}/{p['recall_grade_counts']['red']}，Recall<2% 样本 {p['samples_recall_lt_0.02']}")
    L.append(f"- 对照：同批 α_op=0.60 主审计 S1/S2/S3 Recall = {pct(baseline['S1_recall'])} / {pct(baseline['S2_recall'])} / {pct(baseline['S3_recall'])}（均值 {pct(baseline['S1_S3_mean_recall'])}）")
    L.append(f"- 耗时 {heavy['elapsed_s']:.1f} s")
    L.append("")
    L.append("## 2) 第三方 SatelliteCloudGenerator 生成云（冻结 eval_scg_v72 协议）")
    L.append("")
    L.append(f"- SCG version {scg['protocol']['scg_version']}，commit `{scg['protocol']['scg_commit'][:12]}…`，SCG_OPTIONS={scg['protocol']['scg_options']}")
    L.append(f"- 云种子 {scg['protocol']['cloud_seeds']}；每样本每种子 1 个随机季节被加云，4 季全部过 OCM（共 {scg['protocol']['frames']} 帧）")
    L.append(f"- 真值云：SCG 返回的通道一致 opacity mask（`mask_channel_spread_max`={scg['protocol']['mask_channel_spread_max']:.2e}）；主阈值 ≥{scg['pooled_all_seeds']['threshold_primary']:.2f}（=0.60×0.5，与 cloud_haze α=0.60 的 M≥0.5 等效不透明度）；replay 确定性={scg['protocol']['replay_deterministic']}")
    L.append("")
    L.append("| 云种子 | Recall | Precision | IoU | Recall 灯号 |")
    L.append("|---|---:|---:|---:|---|")
    for sd in scg["by_seed"]:
        b = scg["by_seed"][sd]
        L.append(f"| {sd} | {pct(b['recall'])} | {pct(b['precision'])} | {pct(b['iou'])} | {b['grade']} |")
    pb = scg["pooled_all_seeds"]
    L.append(f"| **三种子合并** | **{pct(pb['recall'])}** | {pct(pb['precision'])} | {pct(pb['iou'])} | **{pb['grade']}** |")
    L.append("")
    L.append("- 阈值敏感性（三种子合并）：")
    L.append("")
    L.append("| SCG mask 阈值 | 真值云占观测比 | Recall | Precision | IoU |")
    L.append("|---:|---:|---:|---:|---:|")
    for th, v in scg["threshold_sensitivity_pooled"].items():
        L.append(f"| ≥{th} | {pct(v['truth_area_share_of_observed'])} | {pct(v['recall'])} | {pct(v['precision'])} | {pct(v['iou'])} |")
    L.append("")
    p = scg["per_sample_summary_pooled"]
    L.append(f"- SCG 逐样本 Recall（三种子合并，阈值0.30）：中位 {pct(p['recall']['median'])}，p10–p90 {pct(p['recall']['p10'])}–{pct(p['recall']['p90'])}，绿/黄/红={p['recall_grade_counts']['green']}/{p['recall_grade_counts']['yellow']}/{p['recall_grade_counts']['red']}，Recall<2% 样本 {p['samples_recall_lt_0.02']}")
    share_txt = ", ".join(f"class{k}={pct(v)}" for k, v in pb["class_share"].items())
    L.append(f"- class 占比（三种子合并）：{share_txt}；class3 占比 {pct(pb['class3_shadow_share'])}")
    L.append(f"- 耗时 {scg['elapsed_s']:.1f} s")
    L.append("")
    (qdir / "q01d_extra_scenarios.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(json.dumps({"ok": True, "elapsed_s": round(time.perf_counter() - t_all, 1)}))


if __name__ == "__main__":
    main()
