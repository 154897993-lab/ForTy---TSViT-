"""Generate versioned continuous-field masks from frozen validation scene plans.

The old rows supply the sample pairing, physical seed, coverage and strength.
Their toroidal assets and hashes remain intact. New rows bind expanded v2.2
assets; they must be evaluated with a separately approved contract.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .cloud_haze_v1_1 import (
    CloudHazeEngine,
    CloudMask,
    continuous_field,
    mask_from_field,
    paired_masks,
)
from ruan_vendor.vendor.cloud_haze import C_OVERLAP_IOU_MIN, iou

VERSION = "paired-continuous-feather-v2.2"
SHAPE = (128, 128)
SEASONS = 4
COVERAGE_TOLERANCE = 0.02


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def array_sha(data):
    return sha_bytes(np.ascontiguousarray(data).tobytes())


def _seasons(row):
    return tuple(int(s) for s in row["seasons"].split(";") if s)


def _offsets(row):
    return tuple(tuple(offset) for offset in json.loads(row["offsets"]))


def _coverage(row):
    values = json.loads(row["coverage_target"])
    if not values or len(set(values)) != 1 or not 0.1 <= values[0] <= 0.7:
        raise ValueError("Expected the same target coverage in every affected season")
    return values[0]


def _signed(index, extent):
    return (index + extent // 2) % extent - extent // 2


def _geometry_seed(row, kind):
    # Same version-pinned input as derived(stage, 'geometry', sid, kind)
    # in the frozen paired-v2.1 generator. Only the field algorithm changes.
    key = "|".join(
        map(str, ["ruan-paired-synthetic-v2.1-20261117", row["stage"],
                  "validation", 20261116, "geometry", row["sample_id"], kind])
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def validate_pair(s2, s3):
    expected = ("S2", "S3")
    if (s2["scene"], s3["scene"]) != expected:
        raise ValueError("Expected S2 and S3")
    shared = ("sample_id", "split", "stage", "setting", "pair_id", "seasons",
              "coverage_target", "level", "variant", "cloud_strength",
              "haze_strength", "seed", "base_geometry_sha256")
    if any(s2[key] != s3[key] for key in shared) or len(_seasons(s2)) != 2:
        raise ValueError("Paired science parameters or seasons differ")
    if len(_offsets(s2)) != 2 or len(_offsets(s3)) != 2 or _offsets(s2)[0] != _offsets(s3)[0]:
        raise ValueError("The original S2/S3 first window must match")


def _stacks(seasons, masks):
    binary = np.zeros((SEASONS, *SHAPE), dtype=bool)
    soft = np.zeros((SEASONS, *SHAPE), dtype=np.float32)
    for season, mask in zip(seasons, masks):
        binary[season], soft[season] = mask.binary, mask.soft
    return binary, soft


def build_pair(s2, s3):
    """Preserve paired sample assignments and use S3 displacement backoff if needed."""
    validate_pair(s2, s3)
    seasons = _seasons(s2)
    independent = tuple(tuple(_signed(v, n) for v, n in zip(offset, SHAPE))
                        for offset in _offsets(s2))
    anchor = independent[0]
    old_anchor, old_second = _offsets(s3)
    delta = tuple(_signed(j - i, n) for i, j, n in zip(old_anchor, old_second, SHAPE))
    overlap = (anchor, tuple(i + j for i, j in zip(anchor, delta)))
    geometry_seed = _geometry_seed(s2, "pair")
    new = paired_masks(SHAPE, geometry_seed, _coverage(s2), independent, overlap)
    return {
        scene: (*_stacks(seasons, masks), effective, geometry_seed)
        for scene, (masks, effective) in new.items()
    }


def _build_single(row):
    seasons = _seasons(row)
    seed = _geometry_seed(row, "single")
    if row["scene"] == "S0" and not seasons:
        return (*_stacks((), ()), (), seed)
    if row["scene"] != "S1" or len(seasons) != 1 or _offsets(row) != ((0, 0),):
        raise ValueError("Invalid frozen S0/S1 geometry")
    mask = mask_from_field(continuous_field(SHAPE, seed, padding=0), _coverage(row))
    return (*_stacks(seasons, (mask,)), ((0, 0),), seed)


def load_masks(row, manifest):
    root = Path(manifest).resolve().parent
    path = (root / row["mask_path"]).resolve()
    if root not in path.parents or sha_file(path) != row["mask_file_sha256"]:
        raise ValueError("Mask path or SHA256 mismatch")
    with np.load(path, allow_pickle=False) as asset:
        if (str(asset["encoding"]) != VERSION
                or int(asset["sample_id"]) != int(row["sample_id"])
                or str(asset["scene"]) != row["scene"]
                or str(asset["setting"]) != row["setting"]):
            raise ValueError("Mask version or identity mismatch")
        binary, soft = asset["binary"], asset["soft"]
    if binary.shape != (SEASONS, *SHAPE) or soft.shape != binary.shape or soft.dtype != np.float32:
        raise ValueError("Invalid mask tensor schema")
    if array_sha(binary) != row["binary_sha256"] or array_sha(soft) != row["soft_sha256"]:
        raise ValueError("Expanded mask SHA256 mismatch")
    for q, (core, opacity) in enumerate(zip(binary, soft)):
        CloudMask(core, opacity)
        if q not in _seasons(row) and (core.any() or opacity.any()):
            raise ValueError("Mask affects an undeclared season")
    return binary, soft


def apply_scene(image, row, binary, soft):
    """Use the frozen radiometric equations with explicit v2.2 core and opacity."""
    if row["split"] != "validation" or not row["stage"].endswith("_continuous_feather_v2_2"):
        raise ValueError("Expected a versioned v2.2 validation scene")
    if binary.shape != (SEASONS, *SHAPE) or soft.shape != binary.shape:
        raise ValueError("Invalid mask tensor schema")
    source = np.asarray(image)
    if source.shape != (SEASONS, *SHAPE, 10) or source.dtype != np.float32 or not np.isfinite(source).all():
        raise ValueError("Expected normalized float32 optical values")
    out = source.copy()
    engine = CloudHazeEngine()
    for q, coverage in zip(_seasons(row), json.loads(row["coverage_target"]), strict=True):
        out, _ = engine.degrade(
            out, seed=int(row["seed"]), level=row["level"], variant=row["variant"],
            seasons=[q], mask=CloudMask(binary[q], soft[q]), cloud_coverage=float(coverage),
            cloud_strength=float(row["cloud_strength"]), haze_strength=float(row["haze_strength"]),
        )
    return out


def _read(path, selected):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Only frozen validation scenes are supported")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", r["setting"]) or not r["sample_id"].isdigit() for r in rows):
        raise ValueError("Invalid validation sample or setting identifier")
    return [r for r in rows if selected is None or int(r["sample_id"]) in selected]


def _row_with_assets(row, assets, root):
    binary, soft, effective, geom_seed = assets
    seasons = _seasons(row)
    active = [float(binary[s].mean()) for s in seasons]
    path = root / "masks" / f"{row['sample_id']}_{row['scene']}_{row['setting']}.npz"
    np.savez_compressed(path, encoding=VERSION, sample_id=int(row["sample_id"]),
                        scene=row["scene"], setting=row["setting"], binary=binary, soft=soft)
    result = {
        key: value for key, value in row.items()
        if key not in {"base_geometry_sha256", "base_field_path", "base_field_file_sha256",
                       "attempts", "fallback_reason", "geometric_iou_upper_bound"}
    }
    result.update(
        stage=f"{row['stage']}_continuous_feather_v2_2",
        pair_id=f"{row['pair_id']}:{VERSION}" if row["pair_id"] else "",
        parent_stage=row["stage"],
        parent_binary_sha256=row["binary_sha256"],
        parent_soft_sha256=row["soft_sha256"],
        parent_offsets=row["offsets"],
        parent_fallback=row["fallback"],
        parent_actual_iou=row["actual_iou"],
        mask_path=path.relative_to(root).as_posix(),
        mask_file_sha256=sha_file(path), binary_sha256=array_sha(binary),
        soft_sha256=array_sha(soft), offsets=json.dumps(effective),
        geometry_seed=geom_seed, rng_stream=f"{VERSION}|geometry:{geom_seed}",
        coverage_actual=json.dumps(active),
        actual_iou=iou(binary[seasons[0]], binary[seasons[1]]) if len(seasons) == 2 else 0.0,
    )
    result["coverage_pass"] = all(abs(a-b) <= COVERAGE_TOLERANCE
                                  for a, b in zip(active, json.loads(row["coverage_target"]), strict=True))
    result["iou_pass"] = row["scene"] != "S3" or result["actual_iou"] >= C_OVERLAP_IOU_MIN
    result["fallback"] = row["scene"] == "S3" and effective[0] == effective[1] and _offsets(row)[0] != _offsets(row)[1]
    return result


def _write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _group_cases(rows):
    grouped = {}
    for row in rows:
        key = row["sample_id"], row["setting"]
        case = grouped.setdefault(key, {})
        if row["scene"] in case:
            raise ValueError("Duplicate scene row")
        case[row["scene"]] = row
    for (_, setting), case in grouped.items():
        expected = {"S0", "S1", "S2", "S3"} if setting == "main" else {"S2", "S3"}
        if set(case) != expected:
            raise ValueError(f"Incomplete cases for {setting}")
    return grouped


def audit_geometry(main, derived, selected=None):
    """Check all retained placements without reading any image or writing assets."""
    groups = _group_cases(_read(main, selected) + _read(derived, selected))
    records = []
    cache = {}
    for (sid, setting), case in sorted(groups.items()):
        members = [case[q] for q in ("S2", "S3")]
        validate_pair(*members)
        key = (sid, members[0]["stage"], members[0]["seasons"],
               members[0]["coverage_target"], members[0]["offsets"], members[1]["offsets"])
        if key not in cache:
            # Reuse the same geometry for the light/medium/heavy settings.
            cache[key] = build_pair(*members)
        for row in members:
            binary, soft, effective, _ = cache[key][row["scene"]]
            q, r = _seasons(row)
            records.append({
                "sample_id": int(sid), "setting": setting, "scene": row["scene"],
                "coverage_error": max(abs(float(binary[s].mean())-_coverage(row)) for s in (q, r)),
                "iou": iou(binary[q], binary[r]),
                "effective_offsets": effective,
                "halo_pixels": int(((soft > 0) & ~binary).sum()),
            })
        # Drop per-sample assets after the last setting.
        if setting == "strict":
            cache.clear()
    return records


def generate(main, derived, out, sample_ids=None):
    selected = None if sample_ids is None else set(sample_ids)
    rows = _read(main, selected) + _read(derived, selected)
    if not rows or (selected is not None and {int(r["sample_id"]) for r in rows} != selected):
        raise ValueError("Requested validation sample IDs could not all be loaded")
    cases = _group_cases(rows)
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    (root / "masks").mkdir()
    new_main, new_derived = [], []
    for (_, setting), case in sorted(cases.items()):
        built = build_pair(case["S2"], case["S3"])
        fresh = [_row_with_assets(case[q], _build_single(case[q]) if q in ("S0","S1") else built[q], root)
                 for q in sorted(case)]
        (new_main if setting == "main" else new_derived).extend(fresh)
    for name, collection in (("eval_manifest.csv", new_main), ("derived_manifest.csv", new_derived)):
        if collection:
            _write_rows(root / name, collection)
    receipt = {
        "version": VERSION, "split": "validation", "official_test_accessed": False,
        "parent_main_sha256": sha_file(main), "parent_derived_sha256": sha_file(derived),
        "main_rows": len(new_main), "derived_rows": len(new_derived),
        "output_hashes": {name: sha_file(root / name) for name in ("eval_manifest.csv", "derived_manifest.csv")
                          if (root / name).is_file()},
        "coverage_pass": all(r["coverage_pass"] for r in new_main + new_derived),
        "overlap_iou_pass": all(r["iou_pass"] for r in new_main + new_derived),
    }
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", required=True)
    p.add_argument("--derived", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sample-id", type=int, action="append")
    args = p.parse_args()
    print(json.dumps(generate(args.main, args.derived, args.out, args.sample_id)))


if __name__ == "__main__":
    main()
