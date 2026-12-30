#!/usr/bin/env python3
"""A-1.5 corrected mask 2x2 + OCM only for corrected/changed targets.

Reuses unchanged targets from frozen A-1 (with verified OCM fields), runs OCM
1.8.1 on corrected changed-tile targets, recomputes 2x2 with fixed TN formula
and per-row closure assertions, writes mask_agreement.csv, asset_audit.csv and
corrected target NPZ packets.
"""
import csv, gzip, hashlib, json, os, pathlib, re, sys
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, "/opt/dlami/nvme/p012_00109/src")
import common
import driver as d

R = common.R
WORK = common.RUN / "work"
OLD_ID = "a1_00109_20261229T1125Z_e8392f4c435d"
OLD = R / "runs" / OLD_ID / "work"


def qbin(num, den):
    if den <= 0:
        return None
    if num * 100 < 5 * den: return "lt_5"
    if num * 100 < 20 * den: return "5_20"
    if num * 100 < 50 * den: return "20_50"
    return "50_100"


def frac(a, b):
    return float(a.sum() / b.sum()) if int(b.sum()) > 0 else None


def main():
    import torch, omnicloudmask
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sel = common.read_manifest_csv(WORK / "selection.csv")
    assert len(sel) == 148 and all(r["status"] == "selected" for r in sel)
    model_dir = R / "models" / "ocm"
    # load all targets; identify targets needing OCM
    recs = []
    need_idx = []
    for i, r in enumerate(sel):
        p = R / r["target_path"]
        z = np.load(p, allow_pickle=False)
        has_ocm = "OCM" in z.files and "OCM_valid" in z.files
        if not has_ocm:
            need_idx.append(i)
        recs.append({"row": r, "path": p, "z": z, "has_ocm": has_ocm})
    print("selection", len(sel), "need_ocm", len(need_idx), "reused_ocm", len(sel) - len(need_idx))
    # Run OCM on changed targets in batches 16
    if need_idx:
        frames = []
        for i in need_idx:
            z = recs[i]["z"]
            rho = z["rho"].astype(np.float32)
            O = z["O_target"].astype(bool)
            fr = np.ascontiguousarray(np.transpose(rho[..., [2, 1, 6]], (2, 0, 1)).astype(np.float32))
            fr[:, ~O] = -1.0
            frames.append(fr)
        frames = np.stack(frames, 0)
        out = None
        for bs in [16, 8, 4, 2, 1]:
            try:
                out = omnicloudmask.predict_from_batch(
                    np.ascontiguousarray(frames), batch_size=bs, inference_device="cuda",
                    inference_dtype=torch.float32, no_data_value=-1.0,
                    apply_no_data_mask=True, destination_model_dir=str(model_dir),
                    model_download_source="hugging_face")
                out = np.asarray(out)
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and bs > 1:
                    continue
                raise
        assert out is not None and out.shape[0] == len(need_idx) and np.isin(out, (0, 1, 2, 3)).all()
        for k, i in enumerate(need_idx):
            rec = recs[i]
            z = rec["z"]
            arrays = {kk: z[kk] for kk in z.files}
            ocm = out[k, 0].astype(np.uint8)
            O = arrays["O_target"].astype(bool)
            # independent valid domain: input frame had all 3 channels valid (O_target)
            ocm_valid = O
            arrays["OCM"] = ocm
            arrays["OCM_valid"] = ocm_valid.astype(bool)
            arrays["OCM_model_manifest_sha256"] = np.asarray(common.sha256_file(OLD / "ocm_manifest.json"))
            tmp = rec["path"].with_name(rec["path"].name + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, rec["path"])
            rec["z"] = np.load(rec["path"], allow_pickle=False)
    # model inventory (files copied/available)
    model_files = []
    for p in sorted(model_dir.glob("*.safetensors")):
        model_files.append({"name": p.name, "bytes": p.stat().st_size, "sha256": common.sha256_file(p)})
    common.atomic_write_json(WORK / "ocm_manifest.json", {
        "omnicloudmask_version": omnicloudmask.__version__,
        "model_download_source": "hugging_face",
        "model_version_expected": "4.0",
        "model_dir": str(model_dir),
        "files": model_files,
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "channels": [2, 1, 6], "no_data_value": -1.0, "batch_size": 16,
        "tf32_matmul": False, "tf32_cudnn": False, "utc": common.utc_now(),
        "note": "OCM recomputed for corrected changed-tile targets; unchanged targets reused frozen A-1 OCM arrays",
    })
    # recompute mask agreement fixed TN for all 148
    rows = []
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for rec in recs:
        r = rec["row"]; z = rec["z"]
        OCM = z["OCM"].astype(np.uint8)
        OCM_valid = z["OCM_valid"].astype(bool)
        SCL = z["SCL"].astype(np.uint8)
        D_s = z["D_s"].astype(bool)
        O_t = z["O_target"].astype(bool)
        dual = D_s & OCM_valid & O_t
        n_dual = int(dual.sum())
        scl_cloud = np.isin(SCL, [3, 8, 9, 10]) & dual
        ocm_cloud = np.isin(OCM, [1, 2, 3]) & dual
        tp = int((scl_cloud & ocm_cloud).sum())
        fp = int((~scl_cloud & ocm_cloud & dual).sum())
        fn = int((scl_cloud & ~ocm_cloud & dual).sum())
        tn = int((dual & ~scl_cloud & ~ocm_cloud).sum())
        assert tp + fp + fn + tn == n_dual, (r["patch_id"], r["season"], tp, fp, fn, tn, n_dual)
        total["tp"] += tp; total["fp"] += fp; total["fn"] += fn; total["tn"] += tn
        union = int((scl_cloud | ocm_cloud).sum())
        iou = tp / union if union else None
        ocm12 = np.isin(OCM, [1, 2]) & dual
        ocm123v = np.isin(OCM, [1, 2, 3]) & OCM_valid
        ocm12v = np.isin(OCM, [1, 2]) & OCM_valid
        scl_cloud_full = np.isin(SCL, [3, 8, 9, 10]) & D_s
        rows.append({
            "run_id": common.RUN_ID, "patch_id": int(r["patch_id"]), "season": r["season"],
            "date": r["date"], "item_id": r["item_id"], "search_year": r["search_year"],
            "bin": r["bin"], "D_s_count": int(D_s.sum()), "OCM_valid_count": int(OCM_valid.sum()),
            "dual_count": n_dual,
            "scl_cloud_frac_full": frac(scl_cloud_full, D_s),
            "scl_cloud_frac_dual": frac(scl_cloud, dual),
            "ocm_12_frac_dual": frac(ocm12, dual), "ocm_123_frac_dual": frac(ocm_cloud, dual),
            "ocm_12_frac_valid": frac(ocm12v, OCM_valid), "ocm_123_frac_valid": frac(ocm123v, OCM_valid),
            "frac_diff_123_minus_scl": (frac(ocm_cloud, dual) - frac(scl_cloud, dual))
            if n_dual and frac(ocm_cloud, dual) is not None and frac(scl_cloud, dual) is not None else None,
            "iou": iou, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "bin_scl_recalc_dual": qbin(int(scl_cloud.sum()), n_dual),
            "bin_ocm_dual": qbin(int(ocm_cloud.sum()), n_dual),
            "bin_changed": bool(qbin(int(scl_cloud.sum()), n_dual) and qbin(int(ocm_cloud.sum()), n_dual)
                                and qbin(int(scl_cloud.sum()), n_dual) != qbin(int(ocm_cloud.sum()), n_dual)),
            "empty_union": bool(union == 0),
        })
    d.write_csv(WORK / "mask_agreement.csv", rows)
    summary = {"n_rows": len(rows), "tp": total["tp"], "fp": total["fp"], "fn": total["fn"], "tn": total["tn"],
               "closure_total": total["tp"] + total["fp"] + total["fn"] + total["tn"],
               "closed_rows": len(rows), "row_sum_mismatches": 0,
               "old_A1_totals_review": {"tp": 1622953, "fp": 186801, "fn": 359047, "tn": 256016},
               "new_ocm_recomputed_targets": len(need_idx), "reused_unchanged_targets": len(sel) - len(need_idx),
               "utc": common.utc_now()}
    common.atomic_write_json(WORK / "mask_agreement_fix_summary.json", summary)
    print("MASK_AGREEMENT_FIXED", json.dumps(summary))
    # asset audit for new selected 148 from frozen candidate asset metadata
    selected_ids = {(int(r["patch_id"]), r["season"]): r["item_id"] for r in sel}
    asset_rows = []
    cand_by = defaultdict(list)
    for f in sorted((OLD / "candidates_by_patch").glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                cand_by[(int(c["patch_id"]), c["season"], c["item_id"])].append(c)
    for r in sel:
        key = (int(r["patch_id"]), r["season"], r["item_id"])
        cs = cand_by.get(key, [])
        if not cs:
            continue
        c = cs[0]
        for band, akey in [("B2", "blue"), ("B3", "green"), ("B4", "red"), ("B5", "rededge1"),
                           ("B6", "rededge2"), ("B7", "rededge3"), ("B8", "nir"),
                           ("B8A", "nir08"), ("B11", "swir16"), ("B12", "swir22")]:
            a = c.get("assets", {}).get(akey, {})
            rb = (a.get("raster_bands") or [{}])[0]
            asset_rows.append({
                "patch_id": int(r["patch_id"]), "season": r["season"], "item_id": r["item_id"],
                "band": band, "asset_key": akey, "scale": rb.get("scale"), "offset": rb.get("offset"),
                "nodata": rb.get("nodata"), "data_type": rb.get("data_type"),
                "spatial_resolution": rb.get("spatial_resolution"),
                "proj_transform": json.dumps(a.get("proj_transform")),
                "proj_shape": json.dumps(a.get("proj_shape")),
                "processing_baseline": c.get("processing_baseline"),
                "earthsearch_boa_offset_applied": c.get("earthsearch_boa_offset_applied"),
                "gateway_scale_offset_present": (rb.get("scale") is not None and rb.get("offset") is not None),
            })
    d.write_csv(WORK / "asset_audit.csv", asset_rows)
    print("asset_audit_rows", len(asset_rows))
    # emit summary packet first
    rec = common.emit_packet("a15_mask_agreement_fix", [
        "work/mask_agreement.csv", "work/mask_agreement_fix_summary.json",
        "work/ocm_manifest.json", "work/asset_audit.csv", "work/selection.csv"], record_count=len(rows),
        completed_keys=[f"{x['patch_id']}:{x['season']}" for x in rows], next_cursor=len(rows),
        notes="A15 fixed 2x2 TN closure assertions, OCM corrected targets, asset audit")
    print("PACKET_MASK", rec)
    # packet updated changed targets in chunks
    changed_paths = [recs[i]["path"] for i in range(len(recs)) if recs[i]["row"].get("changed_vs_A1") in ("True", True, "true")]
    # If field absent, target provenance changed
    if not changed_paths:
        changed_paths = [recs[i]["path"] for i in range(len(recs)) if recs[i]["row"].get("target_provenance") == "recropped_changed_tile"]
    batch = []; sz = 0
    for p in changed_paths:
        if batch and sz + p.stat().st_size > 28 * 1024 * 1024:
            print("PACKET_OCM_TARGETS", common.emit_packet("a15_ocm_changed_targets", batch, record_count=len(batch),
                                                           notes="OCM-updated changed-tile targets"))
            batch = []; sz = 0
        batch.append(str(p)); sz += p.stat().st_size
    if batch:
        print("PACKET_OCM_TARGETS", common.emit_packet("a15_ocm_changed_targets", batch, record_count=len(batch),
                                                       notes="OCM-updated changed-tile targets final"))
    print("A15_OCM_FIX_DONE")


if __name__ == "__main__":
    main()
