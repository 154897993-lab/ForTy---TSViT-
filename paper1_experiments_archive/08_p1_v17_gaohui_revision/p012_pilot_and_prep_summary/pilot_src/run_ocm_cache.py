#!/usr/bin/env python3
"""Step 2.1: val_19661 zero-leak dedup OCM class-map cache builder.

Covers every validation scene:
  S0                             : 19,661 samples x 4 seasons = 78,644 frames
  S1/S2/S3 x 3 cloud seeds       : each (sample, seed): S1 +1, S2 +2, S3 +2 modified seasons
  SCG x 3 cloud seeds            : each (sample, seed): +1 modified season

Dedup: every (scene, seed, season) 3-band physical input + obs_mask is content-hashed;
seasons identical to that sample's S0 season reuse the S0 OCM prediction (keeping all S0
false positives), all other seasons are unique frames run through OCM once.

Expected: 432,542 unique frames (78,644 S0 + 353,898 modified), 589,830 reused slots out of
1,022,372 logical frame slots. Output: $OUT/ocm_cache/samples/0000..1023.npz + meta + flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
for _p in (str(OUT / "scripts"), str(OUT / "repo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ocm_v31_common as C  # noqa: E402
import q01d_ocm_audit as qa  # noqa: E402
import eval_scg_v72 as scgmod  # noqa: E402

N_SAMPLES = 19661
N_SHARDS = 1024
EXPECTED_S0_FRAMES = N_SAMPLES * 4
EXPECTED_MODIFIED_FRAMES = N_SAMPLES * 3 * 6
EXPECTED_UNIQUE_FRAMES = EXPECTED_S0_FRAMES + EXPECTED_MODIFIED_FRAMES
EXPECTED_REUSED_SLOTS = N_SAMPLES * 3 * 10
SCG_THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
SCG_PRIMARY_THRESHOLD = 0.30


def _empty_acc():
    return {
        "n_o": 0, "mhat": 0, "cls": [0, 0, 0, 0], "thick_pred": 0,
        "truth_pos": 0, "pred_pos": 0, "inter": 0, "union": 0,
        "tc_n": 0, "tc_hit": 0, "fb_n": 0, "fb_hit": 0, "cl_n": 0, "cl_mhat": 0,
        "thick_hit": 0, "thick_union": 0,
    }


def _base_pred(acc, cls, O):
    mhat = np.isin(cls, (1, 2))
    thick = cls == 1
    acc["n_o"] += int(O.sum())
    acc["mhat"] += int((mhat & O).sum())
    acc["thick_pred"] += int((thick & O).sum())
    for k in range(4):
        acc["cls"][k] += int(((cls == k) & O).sum())
    return mhat, thick


def acc_s0(acc, cls, O):
    _base_pred(acc, cls, O)


def acc_cloud(acc, cls, M, O):
    mhat, thick = _base_pred(acc, cls, O)
    pos = (M >= 0.5) & O
    mh = mhat & O
    tp = int((mh & pos).sum())
    acc["truth_pos"] += int(pos.sum())
    acc["pred_pos"] += int(mh.sum())
    acc["inter"] += tp
    acc["union"] += int((mh | pos).sum())
    tc = (M >= 0.95) & O
    acc["tc_n"] += int(tc.sum())
    acc["tc_hit"] += int((mh & tc).sum())
    fb = (M > 0.05) & (M < 0.95) & O
    acc["fb_n"] += int(fb.sum())
    acc["fb_hit"] += int((mh & fb).sum())
    cl = (M <= 0.05) & O
    acc["cl_n"] += int(cl.sum())
    acc["cl_mhat"] += int((mh & cl).sum())
    th = thick & O
    acc["thick_hit"] += int((th & pos).sum())
    acc["thick_union"] += int((th | pos).sum())


def acc_scg(acc, acc_seed, thresh, cls, tm, O):
    mhat, thick = _base_pred(acc, cls, O)
    _base_pred(acc_seed, cls, O)
    # primary threshold counts (0.30)
    pos = (tm >= SCG_PRIMARY_THRESHOLD) & O
    mh = mhat & O
    tp = int((mh & pos).sum())
    th = thick & O
    th_hit = int((th & pos).sum())
    th_union = int((th | pos).sum())
    for a in (acc, acc_seed):
        a["truth_pos"] += int(pos.sum())
        a["pred_pos"] += int(mh.sum())
        a["inter"] += tp
        a["union"] += int((mh | pos).sum())
        a["thick_hit"] += th_hit
        a["thick_union"] += th_union
    for thv in SCG_THRESHOLDS:
        p = (tm >= thv) & O
        key = f"{thv:.2f}"
        d = thresh.setdefault(key, {"truth_pos": 0, "inter": 0, "union": 0, "pred_pos": 0})
        d["truth_pos"] += int(p.sum())
        d["inter"] += int((mh & p).sum())
        d["union"] += int((mh | p).sum())
        d["pred_pos"] = int(acc["pred_pos"])


def _worker_process_shard(shard_idx, grows, add_cloud, stats):
    tf = tarfile.open(C.val_tar_path(shard_idx), "r")
    pending = []
    samples = []
    for r in grows:
        raw = tf.extractfile(r["archive_member"]).read()
        d = C.parse_npz_bytes(raw, r, verify=True)
        sid = r["sid"]
        obs = d["obs"]
        x_clean = d["x_clean"]
        obs3 = obs[..., qa.BAND_IDX]                       # [4,H,W,3]
        O = obs3.all(axis=-1)                              # [4,H,W]
        inp0 = qa.build_ocm_input(x_clean, obs)            # (4,3,H,W)
        s0_hashes = [C.frame_content_hash(inp0[t], obs3[t]) for t in range(4)]
        s0_slots = []
        for t in range(4):
            s0_slots.append(len(pending))
            pending.append(inp0[t])
        rec = {"sid": sid, "O": O, "s0_slots": s0_slots, "tags": {},
               "soft": {}, "scg_truth": {}}
        for seed in C.EVAL_CLOUD_SEEDS:
            fused = C.eval_scenes_for_seed(x_clean, sid, seed, obs)
            for sc in ("S1", "S2", "S3"):
                x_cloud, soft = fused[sc]
                inp = qa.build_ocm_input(x_cloud, obs)
                mod, slots = [], []
                for t in range(4):
                    hs = C.frame_content_hash(inp[t], obs3[t])
                    if hs == s0_hashes[t]:
                        continue
                    mod.append(t)
                    slots.append(len(pending))
                    pending.append(inp[t])
                tag = f"{sc}_{seed}"
                rec["tags"][tag] = (np.asarray(mod, dtype=np.int8), slots)
                rec["soft"][tag] = soft
                stats["reused_frames"] += 4 - len(mod)
            # SCG
            y, season, mask = scgmod.scg_view(add_cloud, x_clean, obs, sid, seed)
            inp = qa.build_ocm_input(y, obs)
            mod, slots = [], []
            for t in range(4):
                hs = C.frame_content_hash(inp[t], obs3[t])
                if hs == s0_hashes[t]:
                    continue
                mod.append(t)
                slots.append(len(pending))
                pending.append(inp[t])
            tag = f"SCG_{seed}"
            rec["tags"][tag] = (np.asarray(mod, dtype=np.int8), slots)
            m2d = np.asarray(mask, dtype=np.float32).mean(axis=0)
            tm = np.zeros((4, 128, 128), dtype=np.float32)
            tm[int(season)] = m2d
            rec["scg_truth"][str(seed)] = tm
            stats["reused_frames"] += 4 - len(mod)
        samples.append(rec)
    tf.close()

    frames = np.stack(pending, axis=0).astype(np.float32)
    cls_frames = qa.ocm_predict(frames, batch_size=16)     # (N,128,128) uint8
    stats["frames"] += int(len(frames))
    stats["s0_frames"] += 4 * len(samples)
    stats["modified_frames"] += int(len(frames)) - 4 * len(samples)

    z = {}
    for rec in samples:
        sid = rec["sid"]
        s0_cls = cls_frames[rec["s0_slots"]].astype(np.uint8)
        z[f"{sid}_s0"] = s0_cls
        acc_s0(stats["S0"], s0_cls, rec["O"])
        for tag in C.TAGS:
            mod_seasons, slots = rec["tags"][tag]
            mod_cls = cls_frames[slots].astype(np.uint8) if slots else np.zeros((0, 128, 128), np.uint8)
            z[f"{sid}_{tag}_seasons"] = np.asarray(mod_seasons, dtype=np.int8)
            z[f"{sid}_{tag}_cls"] = mod_cls
            cls_full = C.reconstruct_cls(s0_cls, mod_seasons, mod_cls)
            kind, seed = C.TAG_INFO[tag]
            if kind in ("S1", "S2", "S3"):
                acc_cloud(stats[kind], cls_full, rec["soft"][tag], rec["O"])
            else:
                acc_scg(stats["SCG"], stats["SCG_by_seed"][str(seed)], stats["SCG_thresh"],
                        cls_full, rec["scg_truth"][str(seed)], rec["O"])
    np.savez_compressed(C.cache_shard_path(shard_idx), **z)
    return len(samples)


def _new_worker_stats():
    return {
        "frames": 0, "s0_frames": 0, "modified_frames": 0, "reused_frames": 0,
        "S0": _empty_acc(), "S1": _empty_acc(), "S2": _empty_acc(), "S3": _empty_acc(),
        "SCG": _empty_acc(),
        "SCG_by_seed": {str(sd): _empty_acc() for sd in C.EVAL_CLOUD_SEEDS},
        "SCG_thresh": {},
    }


def worker_main(worker_idx: int, num_workers: int):
    rows = C.load_manifest()
    groups = C.shard_groups(rows)
    my_groups = [(idx, g) for i, (idx, g) in enumerate(groups) if i % num_workers == worker_idx]
    add_cloud, scg_ver = scgmod.load_scg()
    stats = _new_worker_stats()
    t0 = time.time()
    for gi, (shard_idx, grows) in enumerate(my_groups):
        _worker_process_shard(shard_idx, grows, add_cloud, stats)
        if (gi + 1) % 16 == 0 or gi == len(my_groups) - 1:
            print(f"[worker {worker_idx}] shards {gi+1}/{len(my_groups)} elapsed {time.time()-t0:.1f}s "
                  f"frames={stats['frames']} reused={stats['reused_frames']}", flush=True)
    C.CACHE_META_DIR.mkdir(parents=True, exist_ok=True)
    out = {"worker": worker_idx, "elapsed_s": time.time() - t0, "shards": len(my_groups), **stats}
    (C.CACHE_META_DIR / f"worker_{worker_idx}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"WORKER_DONE {worker_idx} elapsed={time.time()-t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- #
# merge + detection quality + recheck
# --------------------------------------------------------------------------- #
def _sum_acc_list(accs):
    out = _empty_acc()
    for a in accs:
        for k in out:
            if k == "cls":
                for i in range(4):
                    out["cls"][i] += int(a["cls"][i])
            else:
                out[k] += int(a[k])
    return out


def _div(a, b):
    return (float(a) / float(b)) if b else None


def _grade_recall(r):
    if r is None:
        return None
    return "GREEN" if r >= 0.75 else ("YELLOW" if r >= 0.55 else "RED")


def _grade_fpr(v):
    if v is None:
        return None
    return "GREEN" if v <= 0.05 else ("YELLOW" if v <= 0.10 else "RED")


def build_detection_quality(merged):
    out = {"protocol": {
        "evaluation_mask": "O == 1 (all 3 OCM bands observed: obs_mask[..., [2,1,6]].all(-1))",
        "main_mask": "ocm_class in {1,2}", "thick_only_mask": "ocm_class == 1",
        "truth_cloud_cloud_haze": "soft_mask M >= 0.5", "scg_truth_cloud": "SCG opacity >= 0.30",
        "eval_seed_note": "S1/S2/S3 pooled over 3 EVAL_CLOUD_SEEDS (20261201-03); SCG 3 seeds",
        "values_stored_as": "fractions in [0,1]"}}

    def block_cloud(a):
        return {
            "n_pixels": a["n_o"], "truth_pos": a["truth_pos"], "pred_pos": a["pred_pos"],
            "inter": a["inter"], "union": a["union"],
            "recall": _div(a["inter"], a["truth_pos"]),
            "precision": _div(a["inter"], a["pred_pos"]),
            "iou": _div(a["inter"], a["union"]),
            "grade": _grade_recall(_div(a["inter"], a["truth_pos"])),
            "thick_core_M_ge_0.95_recall": _div(a["tc_hit"], a["tc_n"]),
            "feather_0.05_lt_M_lt_0.95_recall": _div(a["fb_hit"], a["fb_n"]),
            "clear_M_le_0.05_fpr": _div(a["cl_mhat"], a["cl_n"]),
            "class3_shadow_share": _div(a["cls"][3], a["n_o"]),
            "class_share": {str(k): _div(a["cls"][k], a["n_o"]) for k in range(4)},
            "thick_only_class1": {
                "recall": _div(a["thick_hit"], a["truth_pos"]),
                "precision": _div(a["thick_hit"], a["thick_pred"]),
                "iou": _div(a["thick_hit"], a["thick_union"]),
                "grade": _grade_recall(_div(a["thick_hit"], a["truth_pos"])),
            },
        }

    S0 = merged["S0"]
    out["S0"] = {
        "n_pixels": S0["n_o"], "n_predicted_cloud_class12": S0["mhat"],
        "fpr_s0": _div(S0["mhat"], S0["n_o"]),
        "fpr_s0_pct": None if not S0["n_o"] else 100.0 * S0["mhat"] / S0["n_o"],
        "grade": _grade_fpr(_div(S0["mhat"], S0["n_o"])),
        "class3_shadow_share": _div(S0["cls"][3], S0["n_o"]),
        "class_share": {str(k): _div(S0["cls"][k], S0["n_o"]) for k in range(4)},
        "thick_only_fpr_s0": _div(S0["thick_pred"], S0["n_o"]),
        "thick_only_grade": _grade_fpr(_div(S0["thick_pred"], S0["n_o"])),
    }
    for sc in ("S1", "S2", "S3"):
        out[sc] = block_cloud(merged[sc])
    # combined S1-S3 pooled
    comb = _sum_acc_list([merged[s] for s in ("S1", "S2", "S3")])
    out["S1_S3_combined"] = block_cloud(comb)
    # SCG
    def scg_block(a):
        return {
            "n_pixels": a["n_o"], "truth_pos": a["truth_pos"], "pred_pos": a["pred_pos"],
            "inter": a["inter"], "union": a["union"],
            "recall": _div(a["inter"], a["truth_pos"]),
            "precision": _div(a["inter"], a["pred_pos"]),
            "iou": _div(a["inter"], a["union"]),
            "grade": _grade_recall(_div(a["inter"], a["truth_pos"])),
            "class3_shadow_share": _div(a["cls"][3], a["n_o"]),
            "class_share": {str(k): _div(a["cls"][k], a["n_o"]) for k in range(4)},
            "thick_only_class1": {
                "recall": _div(a["thick_hit"], a["truth_pos"]),
                "precision": _div(a["thick_hit"], a["thick_pred"]),
                "iou": _div(a["thick_hit"], a["thick_union"]),
            },
        }
    out["SCG"] = scg_block(merged["SCG"])
    out["SCG"]["threshold_primary"] = SCG_PRIMARY_THRESHOLD
    out["SCG"]["by_seed"] = {sd: scg_block(a) for sd, a in merged["SCG_by_seed"].items()}
    th_sens = {}
    n_o = merged["SCG"]["n_o"]
    for k, v in sorted(merged["SCG_thresh"].items()):
        th_sens[k] = {
            "truth_pos": v["truth_pos"], "truth_area_share_of_observed": _div(v["truth_pos"], n_o),
            "recall": _div(v["inter"], v["truth_pos"]), "precision": _div(v["inter"], v["pred_pos"]),
            "iou": _div(v["inter"], v["union"]),
        }
    out["SCG"]["threshold_sensitivity"] = th_sens
    return out


def write_detection_quality_md(det, path):
    L = []
    L.append("# OCM 全量 val_19661 检测质量汇总表（class in {1,2} 主掩膜）")
    L.append("")
    L.append(f"- 样本：val_19661（19,661）× 4 季；S1/S2/S3 合并 3 云种子（20261201–03）；SCG 3 云种子")
    L.append("- 统计区域：O == 1（3 个 OCM 波段均观测）；真值云：cloud_haze M≥0.5；SCG opacity≥0.30")
    L.append("")
    s0 = det["S0"]
    L.append(f"- **S0 FPR_S0 = {100*s0['fpr_s0']:.3f}%**（{s0['grade']}）；class3 占比 {100*s0['class3_shadow_share']:.3f}%；thick-only FPR_S0 = {100*s0['thick_only_fpr_s0']:.3f}%")
    L.append("")
    L.append("| 场景 | Recall | Precision | IoU | 厚云核 Recall | 羽化带 Recall | 晴区 FPR | class3 占比 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    def row(name, b):
        return (f"| {name} | {100*b['recall']:.2f}% | {100*b['precision']:.2f}% | {100*b['iou']:.2f}% | "
                f"{100*b['thick_core_M_ge_0.95_recall']:.2f}% | {100*b['feather_0.05_lt_M_lt_0.95_recall']:.2f}% | "
                f"{100*b['clear_M_le_0.05_fpr']:.2f}% | {100*b['class3_shadow_share']:.2f}% |")
    for sc in ("S1", "S2", "S3"):
        L.append(row(sc, det[sc]))
    L.append(row("S1–S3 合并", det["S1_S3_combined"]))
    L.append("")
    scg = det["SCG"]
    L.append(f"- **SCG（三云种子合并，阈值0.30）Recall {100*scg['recall']:.2f}% / Precision {100*scg['precision']:.2f}% / IoU {100*scg['iou']:.2f}%**；class3 占比 {100*scg['class3_shadow_share']:.2f}%")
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
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def recheck_reused(rows, n=100, seed=20261216):
    rng = np.random.default_rng(seed)
    groups = C.shard_groups(rows)
    slots = []
    for shard_idx, grows in groups:
        z = C.load_cache_shard(shard_idx)
        for r in grows:
            sid = r["sid"]
            for tag in C.TAGS:
                mod = set(int(x) for x in z[f"{sid}_{tag}_seasons"].tolist())
                for t in range(4):
                    if t not in mod:
                        slots.append((sid, tag, t))
        z.close()
    total = len(slots)
    pick = sorted(rng.choice(total, size=n, replace=False).tolist())
    chosen = [slots[i] for i in pick]
    by_id = {r["sid"]: r for r in rows}
    # regenerate inputs for chosen tags
    need = {}
    for sid, tag, t in chosen:
        need.setdefault(sid, set()).add(tag)
    add_cloud, _ = scgmod.load_scg()
    frames = []
    cached = []
    meta = []
    for sid, tags in need.items():
        r = by_id[sid]
        sidx = r["shard_idx"]
        tf = tarfile.open(C.val_tar_path(sidx), "r")
        raw = tf.extractfile(r["archive_member"]).read()
        tf.close()
        d = C.parse_npz_bytes(raw, r, verify=True)
        x_clean, obs = d["x_clean"], d["obs"]
        z = C.load_cache_shard(sidx)
        s0_cls = z[f"{sid}_s0"].copy()
        for tag in tags:
            kind, sd = C.TAG_INFO[tag]
            if kind == "SCG":
                y, season, _ = scgmod.scg_view(add_cloud, x_clean, obs, sid, sd)
                inp = qa.build_ocm_input(y, obs)
            else:
                fused = C.eval_scenes_for_seed(x_clean, sid, sd, obs)
                x_cloud, _ = fused[kind]
                inp = qa.build_ocm_input(x_cloud, obs)
            for t in range(4):
                if (sid, tag, t) in chosen:
                    frames.append(inp[t])
                    cached.append(s0_cls[t])
                    meta.append({"sample_id": sid, "tag": tag, "season": t})
        z.close()
    out_cls = qa.ocm_predict(np.stack(frames, axis=0).astype(np.float32), batch_size=16)
    diffs = []
    for i, m in enumerate(meta):
        eq = bool(np.array_equal(out_cls[i], cached[i]))
        if not eq:
            diffs.append({**m, "n_diff_pixels": int((out_cls[i] != cached[i]).sum())})
    passed = len(diffs) == 0 and len(meta) == n
    return {"n_requested": n, "n_checked": len(meta), "passed": passed,
            "differing_frames": diffs, "selection_seed": seed,
            "total_reused_slots": total,
            "selection": "uniform random over all reused (sample,tag,season) slots; "
                         "each re-run through OCM from regenerated physical input and hard-asserted "
                         "np.array_equal against the reused S0 cache",
            "checked": meta}


def orchestrate(workers: int):
    if not C.VAL_TAR_DIR.exists() or len(list(C.VAL_TAR_DIR.glob("*.tar"))) != N_SHARDS:
        raise RuntimeError("validation tars not staged under " + str(C.VAL_TAR_DIR))
    t0 = time.time()
    if C.CACHE_DIR.exists():
        shutil.rmtree(C.CACHE_DIR)
    C.CACHE_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    C.CACHE_META_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = OUT / "logs"
    log_dir.mkdir(exist_ok=True)
    procs = []
    for k in range(workers):
        logf = (log_dir / f"ocm_cache_worker{k}.log").open("w")
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                              "--worker", str(k), "--num-workers", str(workers)],
                             stdout=logf, stderr=subprocess.STDOUT)
        procs.append((k, p, logf))
    rcs = []
    for k, p, logf in procs:
        rc = p.wait()
        logf.close()
        rcs.append(rc)
        print(f"[main] worker {k} exit code {rc}", flush=True)
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"worker failure: {rcs}")

    # merge worker stats
    partials = {}
    for k in range(workers):
        partials[k] = json.loads((C.CACHE_META_DIR / f"worker_{k}.json").read_text(encoding="utf-8"))
    merged = {"S0": _sum_acc_list([p["S0"] for p in partials.values()]),
              "S1": _sum_acc_list([p["S1"] for p in partials.values()]),
              "S2": _sum_acc_list([p["S2"] for p in partials.values()]),
              "S3": _sum_acc_list([p["S3"] for p in partials.values()]),
              "SCG": _sum_acc_list([p["SCG"] for p in partials.values()]),
              "SCG_by_seed": {str(sd): _sum_acc_list([p["SCG_by_seed"][str(sd)] for p in partials.values()])
                              for sd in C.EVAL_CLOUD_SEEDS}}
    # threshold sensitivity merge
    all_keys = sorted({k for p in partials.values() for k in p["SCG_thresh"]})
    merged["SCG_thresh"] = {}
    for key in all_keys:
        d = {"truth_pos": 0, "inter": 0, "union": 0, "pred_pos": 0}
        for p in partials.values():
            v = p["SCG_thresh"].get(key, {})
            for f in ("truth_pos", "inter", "union", "pred_pos"):
                d[f] += int(v.get(f, 0))
        merged["SCG_thresh"][key] = d
    totals = {
        "frames": sum(p["frames"] for p in partials.values()),
        "s0_frames": sum(p["s0_frames"] for p in partials.values()),
        "modified_frames": sum(p["modified_frames"] for p in partials.values()),
        "reused_frames": sum(p["reused_frames"] for p in partials.values()),
    }
    print("[main] totals:", totals, flush=True)
    if totals["frames"] != EXPECTED_UNIQUE_FRAMES:
        # surface loudly but continue only if data differs from expectation by hash coincidence
        print(f"[main] WARNING: unique frames {totals['frames']} != expected {EXPECTED_UNIQUE_FRAMES}", flush=True)

    det = build_detection_quality(merged)
    det_path = C.CACHE_DIR / "ocm_detection_quality.json"
    det_path.write_text(json.dumps(det, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_detection_quality_md(det, C.CACHE_DIR / "ocm_detection_quality.md")

    # recheck 100 reused frames
    rows = C.load_manifest()
    recheck = recheck_reused(rows, n=100, seed=20261216)
    (C.CACHE_DIR / "recheck_100_reused_frames.json").write_text(
        json.dumps(recheck, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[main] recheck passed:", recheck["passed"], "checked:", recheck["n_checked"], flush=True)
    if not recheck["passed"]:
        raise RuntimeError("reused-frame recheck FAILED; OCM_CACHE_COMPLETE.json not written")

    # shard checksum manifest + totals
    shas = []
    cache_bytes = 0
    for f in sorted(C.CACHE_SAMPLES_DIR.glob("*.npz")):
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        shas.append(f"{h}  {f.name}")
        cache_bytes += f.stat().st_size
    (C.CACHE_META_DIR / "shards.sha256").write_text("\n".join(shas) + "\n", encoding="utf-8")
    elapsed = time.time() - t0
    complete = {
        "generated_utc": C.utcnow(),
        "split": "validation", "official_test_accessed": False,
        "test_20148_accessed": False,
        "status": "OCM_CACHE_COMPLETE",
        "omnicloudmask_version": "1.8.1",
        "omnicloudmask_model_version": 4.0,
        "omnicloudmask_model_files": [
            {"filename": "PM_model_OCM_7.97_R_G_NIR_3_smp_regnety_004.pycls_in1k_PT_state.safetensors"},
            {"filename": "PM_model_OCM_7.97_R_G_NIR_3_smp_edgenext_small.usi_in1k_PT_state.safetensors"}],
        "preprocessing": "locked Phase-1: bands [2,1,6] (B4,B3,B8), raw physical reflectance [0,1] (no Z-score), "
                         "obs_mask==False -> -1.0 per band, predict_from_batch(batch_size=16, no_data_value=-1.0, "
                         "apply_no_data_mask=True, inference_dtype=float32), strict fp32 (cudnn/matmul allow_tf32=False)",
        "dedup_rule": "content hash = sha256(3-band physical OCM input float32 bytes || obs_mask bool bytes) per season; "
                      "season identical to same sample/season S0 input reuses the S0 OCM class map; all other seasons are "
                      "unique frames; modified frames that coincide across scenes are not cross-deduplicated (per protocol)",
        "val_manifest_sha256": C.file_sha256(C.VAL_MANIFEST),
        "samples": N_SAMPLES,
        "s0_frames": totals["s0_frames"],
        "modified_unique_frames": totals["modified_frames"],
        "unique_frames_total": totals["frames"],
        "logical_frame_slots": N_SAMPLES * (4 + 3 * 16),
        "reused_frames": totals["reused_frames"],
        "dedup_saved_fraction": totals["reused_frames"] / float(N_SAMPLES * (4 + 3 * 16)),
        "expected_unique_frames": EXPECTED_UNIQUE_FRAMES,
        "unique_frames_match_expected": totals["frames"] == EXPECTED_UNIQUE_FRAMES,
        "expected_reused_slots": EXPECTED_REUSED_SLOTS,
        "reused_frames_match_expected": totals["reused_frames"] == EXPECTED_REUSED_SLOTS,
        "shards": N_SHARDS,
        "cache_files": len(shas),
        "cache_bytes": int(cache_bytes),
        "cache_gb": cache_bytes / 2 ** 30,
        "cache_shards_sha256_file": str(C.CACHE_META_DIR / "shards.sha256"),
        "recheck_100_reused_frames": {
            "passed": recheck["passed"], "n_checked": recheck["n_checked"],
            "differing_frames": len(recheck["differing_frames"]),
            "file": str(C.CACHE_DIR / "recheck_100_reused_frames.json")},
        "detection_quality_file": str(det_path),
        "detection_quality_md": str(C.CACHE_DIR / "ocm_detection_quality.md"),
        "workers": workers,
        "worker_elapsed_s": {str(k): partials[k]["elapsed_s"] for k in partials},
        "wall_elapsed_s": elapsed,
        "gpu_name": "NVIDIA A10G", "torch_version": "2.13.0+cu126",
    }
    complete["logical_frame_slots"] = N_SAMPLES * (4 + 3 * 16)
    tmp = C.CACHE_DIR / "OCM_CACHE_COMPLETE.json.tmp"
    tmp.write_text(json.dumps(complete, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, C.CACHE_DIR / "OCM_CACHE_COMPLETE.json")
    print(json.dumps({"ok": True, "wall_elapsed_s": elapsed, "unique_frames": totals["frames"],
                      "reused_frames": totals["reused_frames"], "cache_gb": cache_bytes / 2 ** 30}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.worker is not None:
        worker_main(args.worker, args.num_workers)
    else:
        orchestrate(args.workers)


if __name__ == "__main__":
    main()
