#!/usr/bin/env python3
"""Q01e local aggregation from synced validation artifacts:
  1) Block A/B/C validation tables (per seed + mean±SD);
  2) Cloud-mask binned metrics summary (4 bins, mean±SD across seeds);
  3) Spatial-block paired bootstrap 95% CI (2,000 resamples) on block_confusions.csv.
Runs on CPU locally; GPU Block C efficiency benchmark is produced on server A by
q01e_benchmark.py and merged separately.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent  # ext_v31_all
STEP = ROOT.parent         # step3_160k_gaohui
OCM = STEP / "ext_v31_ocm_r"
LEGACY = STEP / "eval"
QDIR = ROOT / "Q01e"
QDIR.mkdir(parents=True, exist_ok=True)

SEEDS = [20261201, 20261202, 20261203]
TRAIN_SEED_LABEL = {20261113: "13", 20261114: "14", 20261115: "15"}
BINS = ["M <= 0.1", "0.1 < M <= 0.5", "0.5 < M <= 0.9", "M > 0.9"]
N_BOOT = 2000
BOOT_SEED = 20261219
N_BLOCKS = 1663
CLASSES = ["natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare"]


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def mean_sd(vals):
    vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return m, sd


def extract_metrics(s):
    """Extract S0/S1/S2/S3/F_cloud/SCG and planted F1 from a full-F eval_summary."""
    scen = s.get("scenarios", {})
    available_scenes = set(scen.keys())

    def scene_f1(key, class_name=None):
        if key not in scen:
            return None
        if class_name is None:
            v = scen[key]
            if isinstance(v, dict) and "forest_macro_f1" in v:
                return v["forest_macro_f1"]
            return None
        cls = scen[key].get("classes", {})
        if class_name in cls and isinstance(cls[class_name], dict):
            return cls[class_name].get("f1")
        return None

    # headline
    if isinstance(s.get("headline"), dict):
        h = {k: s["headline"].get(k) for k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG")}
    else:
        h = {"S0": scene_f1("S0")}
        for sc in ("S1", "S2", "S3"):
            vals = [scene_f1(f"{sc}:{sd}") for sd in SEEDS]
            h[sc] = float(np.mean([v for v in vals if v is not None])) if all(v is not None for v in vals) else None
        cloud_keys = [f"{sc}:{sd}" for sc in ("S1", "S2", "S3") for sd in SEEDS]
        vals = [scene_f1(k) for k in cloud_keys]
        h["F_cloud"] = float(np.mean(vals)) if all(v is not None for v in vals) else s.get("F_cloud")
        scg_keys = [f"SCG:{sd}" for sd in SEEDS]
        vals = [scene_f1(k) for k in scg_keys]
        if all(v is not None for v in vals):
            h["SCG"] = float(np.mean(vals))
        else:
            h["SCG"] = s.get("SCG_forest_macro_f1_mean_3seeds")
    # planted
    p = s.get("planted_f1_by_scene")
    if not isinstance(p, dict):
        p = {}
        p["S0"] = scene_f1("S0", "planted")
        for sc in ("S1", "S2", "S3"):
            vals = [scene_f1(f"{sc}:{sd}", "planted") for sd in SEEDS]
            p[sc] = float(np.mean(vals)) if all(v is not None for v in vals) else None
        cloud_keys = [f"{sc}:{sd}" for sc in ("S1", "S2", "S3") for sd in SEEDS]
        vals = [scene_f1(k, "planted") for k in cloud_keys]
        p["F_cloud"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
        scg_keys = [f"SCG:{sd}" for sd in SEEDS]
        vals = [scene_f1(k, "planted") for k in scg_keys]
        p["SCG"] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    return h, p


def make_method_entries():
    """Return list of method dicts for validation-table and binned aggregation."""
    entries = []

    def add(block, method, method_id, budget, seed, eval_dir, kind="new", binned_dir=None):
        eval_dir = Path(eval_dir)
        entries.append({
            "block": block, "method": method, "method_id": method_id, "budget": budget,
            "seed": int(seed), "eval_dir": eval_dir, "kind": kind,
            "binned_dir": Path(binned_dir) if binned_dir else eval_dir,
            "eval_summary": eval_dir / "eval_summary.json",
            "block_confusions": eval_dir / "block_confusions.csv",
            "binned_json": (Path(binned_dir) if binned_dir else eval_dir) / "cloud_mask_binned_metrics.json",
        })

    # Block A1 160k (new)
    add("A1", "Cloud Dual-BN", "E01_Cloud-DualBN_160k_s13", "160k", 20261113,
        ROOT / "E01" / "seed13" / "eval")
    for sd in (13, 14, 15):
        add("A1", "DualSup-Matched", f"E05_DualSup-Matched_160k_s{sd}", "160k", 20261100 + sd,
            ROOT / "E05" / f"seed{sd}" / "eval")
    # Block A1 20k (new)
    for task, method in (("E02", "Cloud Dual-BN"), ("E03", "Cloud-JSD"), ("E04", "MT-sup")):
        for sd in (13, 14, 15):
            add("A1", method, f"{task}_{method.replace(' ', '-').replace('+', 'plus')}_20k_s{sd}", "20k", 20261100 + sd,
                ROOT / task / f"seed{sd}" / "eval")
    # Block A2 TSViT (20k)
    for sd in (13, 14, 15):
        add("A2", "TSViT-DualSup", f"E08_TSViT-DualSup_20k_s{sd}", "20k", 20261100 + sd,
            ROOT / "E08" / f"seed{sd}" / "eval")
        add("A2", "TSViT-CAC-LN", f"E09_TSViT-CAC-LN_20k_s{sd}", "20k", 20261100 + sd,
            ROOT / "E09" / f"seed{sd}" / "eval")
    e07_eval = ROOT / "E07" / "eval"
    if (e07_eval / "eval_summary.json").is_file():
        add("A2", "TSViT-A", "E07_TSViT-A_20k_s13", "20k", 20261113, e07_eval)
    # Block B2 TENT / BN-only (160k A13-15)
    for sd in (13, 14, 15):
        add("B2", "TENT-PostUpdate + A", f"E13_TENT_A{sd}", "160k", 20261100 + sd,
            ROOT / "E13" / f"A{sd}")
        add("B2", "BN-only + A", f"E13_BN-only_A{sd}", "160k", 20261100 + sd,
            ROOT / "E13" / f"A{sd}" / "bn_only", binned_dir=ROOT / "E13" / f"A{sd}" / "bn_only")
    # Block B1 E10/E11 (existing full-F)
    for sd in (13, 14, 15):
        add("B1", "OCM-R + A (E10)", f"E10_OCM-R+A_A{sd}", "160k", 20261100 + sd,
            OCM / "eval" / f"A{sd}", kind="e10e11")
        add("B1", "OCM-R + CAC* (E11)", f"E11_OCM-R+CACstar_CACstar{sd}", "160k", 20261100 + sd,
            OCM / "eval" / f"CACstar{sd}", kind="e10e11")
    # Legacy baseline evals (Block A1/B1)
    for sd in (13, 14, 15):
        add("A1", "A (pure, legacy)", f"Legacy_A{sd}", "160k", 20261100 + sd,
            LEGACY / f"A{sd}", kind="legacy")
        add("B1", "Oracle-R + A (legacy)", f"Legacy_Oracle-R+A_{sd}", "160k", 20261100 + sd,
            LEGACY / "AR_160k" / f"A{sd}", kind="legacy")
        add("A1", "CAC* (pure, legacy)", f"Legacy_CACstar{sd}", "160k", 20261100 + sd,
            LEGACY / f"CACstar{sd}_ep5", kind="legacy")
    for sd in (14, 15):
        add("A1", "G (legacy)", f"Legacy_G{sd}", "160k", 20261100 + sd,
            LEGACY / f"G{sd}", kind="legacy")
    return entries


def build_validation_and_binned(entries):
    by_seed_rows = []
    binned_seed_rows = []
    for e in entries:
        if not e["eval_summary"].is_file():
            print(f"[skip missing] {e['method_id']} {e['eval_summary']}")
            continue
        s = jload(e["eval_summary"])
        h, p = extract_metrics(s)
        if s.get("split") != "validation" or s.get("official_test_accessed") is not False:
            raise ValueError(f"compliance failure in {e['eval_summary']}")
        # find checkpoint sha if present
        ckpt_sha = s.get("checkpoint_sha256") or (s.get("training_provenance") or {}).get("checkpoint_sha256")
        by_seed_rows.append({
            "block": e["block"], "method": e["method"], "method_id": e["method_id"],
            "budget": e["budget"], "seed": e["seed"], "kind": e["kind"],
            "S0": h.get("S0"), "S1": h.get("S1"), "S2": h.get("S2"), "S3": h.get("S3"),
            "F_cloud": h.get("F_cloud"), "SCG": h.get("SCG"),
            "planted_S0": p.get("S0"), "planted_F_cloud": p.get("F_cloud"),
            "planted_SCG": p.get("SCG"), "checkpoint_sha256": ckpt_sha,
            "source": str(e["eval_summary"]).replace("\\", "/").split("step3_160k_gaohui/")[-1],
            "split": s.get("split"), "official_test_accessed": s.get("official_test_accessed"),
        })
        if e["binned_json"].is_file():
            bj = jload(e["binned_json"])
            B = bj.get("bins", {})
            for bin_name in BINS:
                if bin_name not in B:
                    continue
                b = B[bin_name]
                f1 = b.get("f1", {})
                iou = b.get("iou", {})
                for metric, val in (
                    ("forest_macro_f1", b.get("forest_macro_f1")),
                    ("miou", b.get("miou")),
                    ("planted_f1", f1.get("planted")),
                    ("planted_iou", iou.get("planted")),
                ):
                    if val is not None:
                        binned_seed_rows.append({
                            "block": e["block"], "method": e["method"], "method_id": e["method_id"],
                            "budget": e["budget"], "seed": e["seed"], "bin": bin_name,
                            "metric": metric, "value_pct": float(val) * 100.0,
                            "n_pixels": b.get("n_pixels"),
                        })
        else:
            print(f"[no binned] {e['method_id']}")

    # validation by-seed CSV
    fields = ["block", "method", "method_id", "budget", "seed", "kind", "S0", "S1", "S2", "S3",
              "F_cloud", "SCG", "planted_S0", "planted_F_cloud", "planted_SCG", "checkpoint_sha256",
              "source", "split", "official_test_accessed"]
    with (QDIR / "q01e_block_abc_validation_by_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in by_seed_rows:
            out = {k: (100.0 * r[k] if k in ("S0", "S1", "S2", "S3", "F_cloud", "SCG", "planted_S0", "planted_F_cloud", "planted_SCG") and r[k] is not None else r[k]) for k in fields}
            w.writerow(out)
    # summary mean±SD across seeds (group by block, method, budget)
    groups = defaultdict(list)
    for r in by_seed_rows:
        groups[(r["block"], r["method"], r["budget"])].append(r)
    summary_rows = []
    for (block, method, budget), rs in sorted(groups.items()):
        row = {"block": block, "method": method, "budget": budget, "n_seeds": len(rs),
               "seeds": ";".join(str(r["seed"]) for r in sorted(rs, key=lambda x: x["seed"]))}
        for m in ("S0", "S1", "S2", "S3", "F_cloud", "SCG", "planted_F_cloud"):
            vals = [r[m] for r in rs if r.get(m) is not None]
            mval, sd = mean_sd(vals)
            row[f"{m}_mean_pct"] = None if mval is None else mval * 100.0
            row[f"{m}_sd_pct"] = None if sd is None else sd * 100.0
        summary_rows.append(row)
    sfields = ["block", "method", "budget", "n_seeds", "seeds"]
    for m in ("S0", "S1", "S2", "S3", "F_cloud", "SCG", "planted_F_cloud"):
        sfields += [f"{m}_mean_pct", f"{m}_sd_pct"]
    with (QDIR / "q01e_block_abc_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields)
        w.writeheader()
        w.writerows(summary_rows)
    # binned CSVs
    bfields = ["block", "method", "method_id", "budget", "seed", "bin", "metric", "value_pct", "n_pixels"]
    with (QDIR / "q01e_binned_by_seed.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bfields)
        w.writeheader()
        w.writerows(binned_seed_rows)
    bgroups = defaultdict(list)
    for r in binned_seed_rows:
        bgroups[(r["block"], r["method"], r["budget"], r["bin"], r["metric"])].append(r)
    bsum = []
    for (block, method, budget, bin_name, metric), rs in sorted(bgroups.items()):
        m, sd = mean_sd([r["value_pct"] for r in rs])
        bsum.append({
            "block": block, "method": method, "budget": budget, "n_seeds": len(rs),
            "seeds": ";".join(str(r["seed"]) for r in sorted(rs, key=lambda x: x["seed"])),
            "bin": bin_name, "metric": metric, "mean_pct": m, "sd_pct": sd,
        })
    bsf = ["block", "method", "budget", "n_seeds", "seeds", "bin", "metric", "mean_pct", "sd_pct"]
    with (QDIR / "q01e_binned_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bsf)
        w.writeheader()
        w.writerows(bsum)
    print(f"[validation] {len(by_seed_rows)} method-seed rows, {len(summary_rows)} summary rows; binned rows {len(binned_seed_rows)} -> {len(bsum)} summary")
    return by_seed_rows, summary_rows, bsum


# ---------------- Bootstrap CI ----------------
def read_block_confusions(path):
    """Return dict (scene, cloud_seed) -> np.ndarray [1663,81] int64 and sorted block ids."""
    path = Path(path)
    by_key = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            scene = row["scene"]
            seed = row.get("cloud_seed", "").strip()
            key = (scene, seed)
            cm = np.asarray(json.loads(row["confusion"]), dtype=np.int32).reshape(81)
            by_key[key][row["block_id"].strip()] = cm
    out = {}
    for key, blocks in by_key.items():
        if len(blocks) != N_BLOCKS:
            raise ValueError(f"{path} {key}: blocks={len(blocks)} != {N_BLOCKS}")
        bids = sorted(blocks.keys())
        arr = np.stack([blocks[b] for b in bids], axis=0)
        out[key] = {"block_ids": bids, "arr": arr}
    return out


def metric_from_agg(agg, kind):
    """agg [R,81] -> [R] metric values in fraction."""
    R = agg.shape[0]
    cm = agg.reshape(R, 9, 9).astype(np.float64)
    cm[:, 0, :] = 0.0
    if kind == "forest_macro_f1":
        idx = [1, 2, 3]
        out = np.zeros(R, dtype=np.float64)
        for i in idx:
            tp = cm[:, i, i]
            support = cm[:, i, :].sum(axis=1)
            predicted = cm[:, :, i].sum(axis=1)
            fn = support - tp
            fp = predicted - tp
            f1 = 2.0 * tp / np.maximum(2.0 * tp + fn + fp, 1.0)
            # if any replicate has zero support -> NaN (extremely unlikely for 1663-block resample)
            f1 = np.where(support > 0, f1, np.nan)
            out += f1
        out /= 3.0
        return out
    if kind == "planted_f1":
        i = 2  # raw class ID 2 = planted (classes: 1 natural, 2 planted, 3 tree_crops)
        tp = cm[:, i, i]
        support = cm[:, i, :].sum(axis=1)
        predicted = cm[:, :, i].sum(axis=1)
        fn = support - tp
        fp = predicted - tp
        f1 = 2.0 * tp / np.maximum(2.0 * tp + fn + fp, 1.0)
        return np.where(support > 0, f1, np.nan)
    raise ValueError(kind)


def scene_keys_for_spec(spec):
    if spec == "S0":
        return [("S0", "")]
    if spec == "SCG":
        return [("SCG", str(sd)) for sd in SEEDS]
    if spec == "F_cloud":
        return [(sc, str(sd)) for sc in ("S1", "S2", "S3") for sd in SEEDS]
    return [(spec, str(sd)) for sd in SEEDS]


def compare_pair_metric(dataA_list, dataB_list, spec, kind, W, block_ids_ref):
    """dataA_list/B_list: list of dict from read_block_confusions, paired by seed."""
    keys = scene_keys_for_spec(spec)
    R = W.shape[0]
    diffs = np.zeros(R, dtype=np.float64)
    obs_diffs = []
    used = 0
    for da, db in zip(dataA_list, dataB_list):
        # verify block ordering identical to ref
        for k in keys:
            if k not in da or k not in db:
                raise KeyError(f"missing scene key {k}")
            if da[k]["block_ids"] != block_ids_ref or db[k]["block_ids"] != block_ids_ref:
                raise ValueError("block ids mismatch across files")
        # observed metric
        def obs(data):
            vals = []
            for k in keys:
                agg = data[k]["arr"].sum(axis=0, keepdims=True)
                vals.append(metric_from_agg(agg, kind)[0])
            return float(np.mean(vals))
        oa, ob = obs(da), obs(db)
        obs_diffs.append(oa - ob)
        # bootstrap
        ma = np.zeros(R, dtype=np.float64)
        mb = np.zeros(R, dtype=np.float64)
        for k in keys:
            aggA = W @ da[k]["arr"].astype(np.float64)
            aggB = W @ db[k]["arr"].astype(np.float64)
            ma += metric_from_agg(aggA, kind)
            mb += metric_from_agg(aggB, kind)
        ma /= len(keys)
        mb /= len(keys)
        diffs += (ma - mb)
        used += 1
    diffs /= used
    obs_eff = float(np.mean(obs_diffs))
    return {
        "observed_effect_pp": obs_eff * 100.0,
        "boot_mean_pp": float(np.nanmean(diffs) * 100.0),
        "ci_low_95_pp": float(np.nanpercentile(diffs, 2.5) * 100.0),
        "ci_high_95_pp": float(np.nanpercentile(diffs, 97.5) * 100.0),
        "n_seed_pairs": used,
    }


def build_bootstrap():
    def p_eval(task, sd):
        if task == "E07":
            return ROOT / "E07" / "eval" / "block_confusions.csv"
        return ROOT / task / f"seed{sd}" / "eval" / "block_confusions.csv"

    def p_e13(sd, bn=False):
        return ROOT / "E13" / f"A{sd}" / ("bn_only" if bn else "") / "block_confusions.csv"

    def p_ocm(group, sd):
        return OCM / "eval" / f"{group}{sd}" / "block_confusions.csv"

    def p_leg(name):
        return LEGACY / name / "block_confusions.csv"

    comparisons = [
        ("E09_minus_E08", "TSViT-CAC-LN - TSViT-DualSup (paired seeds 13/14/15)", "A2",
         [p_eval("E09", s) for s in (13, 14, 15)], [p_eval("E08", s) for s in (13, 14, 15)]),
        ("E01_minus_E05", "Cloud Dual-BN 160k - DualSup-Matched 160k (seed13)", "A1",
         [p_eval("E01", 13)], [p_eval("E05", 13)]),
        ("E02_minus_E03", "Cloud Dual-BN - Cloud-JSD (20k paired seeds)", "A1",
         [p_eval("E02", s) for s in (13, 14, 15)], [p_eval("E03", s) for s in (13, 14, 15)]),
        ("E02_minus_E04", "Cloud Dual-BN - MT-sup (20k paired seeds)", "A1",
         [p_eval("E02", s) for s in (13, 14, 15)], [p_eval("E04", s) for s in (13, 14, 15)]),
        ("E03_minus_E04", "Cloud-JSD - MT-sup (20k paired seeds)", "A1",
         [p_eval("E03", s) for s in (13, 14, 15)], [p_eval("E04", s) for s in (13, 14, 15)]),
        ("E13_TENT_minus_BNonly", "TENT-PostUpdate - BN-only (A13-15 paired)", "B2",
         [p_e13(s, False) for s in (13, 14, 15)], [p_e13(s, True) for s in (13, 14, 15)]),
        ("E10_minus_OracleR", "OCM-R+A - Oracle-R+A (A13-15 paired)", "B1",
         [p_ocm("A", s) for s in (13, 14, 15)], [p_leg(f"AR_160k/A{s}") for s in (13, 14, 15)]),
        ("E11_minus_PureCACstar", "OCM-R+CAC* - pure CAC* (paired)", "B1",
         [p_ocm("CACstar", s) for s in (13, 14, 15)], [p_leg(f"CACstar{s}_ep5") for s in (13, 14, 15)]),
        ("E11_minus_E10", "OCM-R+CAC* (E11) - OCM-R+A (E10) (paired)", "B1",
         [p_ocm("CACstar", s) for s in (13, 14, 15)], [p_ocm("A", s) for s in (13, 14, 15)]),
        ("E10_minus_PureA", "OCM-R+A - pure A (paired)", "B1",
         [p_ocm("A", s) for s in (13, 14, 15)], [p_leg(f"A{s}") for s in (13, 14, 15)]),
        ("E01_minus_PureA", "Cloud Dual-BN 160k - pure A (seed13)", "A1",
         [p_eval("E01", 13)], [p_leg("A13")]),
        ("E05_minus_PureCACstar", "DualSup-Matched 160k - pure CAC* (paired)", "A1",
         [p_eval("E05", s) for s in (13, 14, 15)], [p_leg(f"CACstar{s}_ep5") for s in (13, 14, 15)]),
    ]
    # E07 comparisons only if E07 full-F eval synced
    if p_eval("E07", 13).is_file():  # helper maps E07 to E07/eval
        comparisons += [
            ("E08_minus_E07", "TSViT-DualSup - TSViT-A (seed13)", "A2",
             [p_eval("E08", 13)], [p_eval("E07", 13)]),
            ("E09_minus_E07", "TSViT-CAC-LN - TSViT-A (seed13)", "A2",
             [p_eval("E09", 13)], [p_eval("E07", 13)]),
        ]
    print(f"[bootstrap] {len(comparisons)} comparisons; reading block confusions...", flush=True)
    # preload per-file cache lazily
    cache = {}
    def load_cached(p):
        key = str(p)
        if key not in cache:
            if not Path(p).is_file():
                raise FileNotFoundError(p)
            cache[key] = read_block_confusions(p)
        return cache[key]

    rng = np.random.default_rng(BOOT_SEED)
    # canonical block ids from first readable file
    first = load_cached(comparisons[0][3][0])  # pathA of first comparison
    # choose canonical key among keys; block ids sorted identical across keys
    ref_block_ids = next(iter(first.values()))["block_ids"]
    # counts matrix [N_BOOT,1663] multinomial resampling of blocks
    W = rng.multinomial(N_BLOCKS, np.full(N_BLOCKS, 1.0 / N_BLOCKS), size=N_BOOT).astype(np.float64)
    rows = []
    details = []
    for cid, name, block, pathsA, pathsB in comparisons:
        try:
            dA = [load_cached(p) for p in pathsA]
            dB = [load_cached(p) for p in pathsB]
        except FileNotFoundError as exc:
            print(f"[bootstrap skip] {cid}: {exc}")
            continue
        # available scenes intersection
        avail = set(dA[0].keys()) & set(dB[0].keys())
        for spec in ("S0", "S1", "S2", "S3", "F_cloud", "SCG"):
            keys = scene_keys_for_spec(spec)
            if not all(k in avail for k in keys):
                continue
            for kind in ("forest_macro_f1", "planted_f1"):
                res = compare_pair_metric(dA, dB, spec, kind, W, ref_block_ids)
                row = {"comparison_id": cid, "comparison": name, "block": block,
                       "scene": spec, "metric": kind, **res,
                       "n_boot": N_BOOT, "n_blocks": N_BLOCKS, "boot_seed": BOOT_SEED}
                rows.append(row)
                print(f"[boot] {cid} {spec} {kind}: {res['observed_effect_pp']:+.4f} pp "
                      f"CI [{res['ci_low_95_pp']:+.4f}, {res['ci_high_95_pp']:+.4f}]", flush=True)
        details.append({"comparison_id": cid, "comparison": name, "block": block,
                        "n_seed_pairs": len(dA),
                        "scenes": sorted({r["scene"] for r in rows if r["comparison_id"] == cid})})
    fields = ["comparison_id", "comparison", "block", "scene", "metric", "n_seed_pairs",
              "observed_effect_pp", "boot_mean_pp", "ci_low_95_pp", "ci_high_95_pp",
              "n_boot", "n_blocks", "boot_seed"]
    with (QDIR / "q01e_bootstrap_ci.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (QDIR / "q01e_bootstrap_ci.json").write_text(json.dumps(to_jsonable({
        "protocol": {
            "method": "spatial-block paired bootstrap: resample 1,663 spatial blocks with replacement (same resample for both methods and paired seeds), recompute forest_macro_f1 / planted_f1 from summed confusion matrices, 2,000 replicates, percentile 95% CI",
            "n_boot": N_BOOT, "n_blocks": N_BLOCKS, "boot_seed": BOOT_SEED,
            "F_cloud": "mean over 9 cloud scenes (S1-S3 x 3 eval seeds) of forest_macro_f1 / planted_f1 per replicate; SCG mean over 3 SCG seeds",
            "split": "validation", "official_test_accessed": False,
        },
        "comparisons": details,
        "results": rows,
    }), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[bootstrap] wrote {len(rows)} rows -> {QDIR}")
    return rows


def main():
    entries = make_method_entries()
    by_seed, summ, bsum = build_validation_and_binned(entries)
    boot = build_bootstrap()
    # summary metadata for report
    meta = {"generated_utc": "2026-12-19", "qdir": str(QDIR),
            "n_method_seed_rows": len(by_seed), "n_summary_rows": len(summ),
            "n_binned_rows": len(bsum), "n_bootstrap_rows": len(boot)}
    (QDIR / "q01e_aggregation_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Q01E_SUMMARIZE_DONE")


if __name__ == "__main__":
    main()
