import csv
import hashlib
import itertools
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path.home() / "paper1-forty-v54"
VALIDATION_SHA = "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3"
CLOUD_SEEDS = (20261201, 20261202, 20261203)
COVERAGES = (20, 40, 60, 80)
ALPHAS = (25, 35, 50, 60, 75, 85, 90)
ANCHOR = 40, 60

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def csv_file(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

def fixed(value):
    return f"{Decimal(value) / 100:.2f}"

def draw(sample_id, seed, field, lo, hi):
    material = f"forty-v54-val-rand|{seed}|{sample_id}|{field}".encode("ascii")
    bits = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    value = Decimal(lo) + (Decimal(hi) - Decimal(lo)) * Decimal(bits) / (1 << 64)
    return format(value, ".12f")

def main():
    manifest = ROOT / "inputs" / "validation_manifest.csv"
    assert sha(manifest) == VALIDATION_SHA
    with manifest.open(newline="", encoding="utf-8") as handle:
        sample_ids = []
        for row in csv.DictReader(handle):
            assert row["split"] == "validation"
            sample_ids.append(int(row["sample_id"]))
    assert len(sample_ids) == len(set(sample_ids)) == 19661
    sample_ids.sort()

    grid = tuple(itertools.product(COVERAGES, ALPHAS))
    curves = [(cov, a) for cov, a in grid if (cov == 40 or a == 60) and (cov, a) != ANCHOR]
    heatmap = [(cov, a) for cov, a in grid if cov != 40 and a != 60]
    assert len(curves) == 9 and len(heatmap) == 18
    scan = [("curve", c, a, s) for s in CLOUD_SEEDS for c, a in curves]
    scan.extend(("heatmap", c, a, CLOUD_SEEDS[0]) for c, a in heatmap)
    assert len(scan) == len({row[1:] for row in scan}) == 45

    out = ROOT / "scan-manifests"
    out.mkdir(exist_ok=True)
    grid_path = out / "val_19661_scan45.csv"
    csv_file(grid_path, ["part", "coverage", "alpha_op", "cloud_seed"],
             [(part, fixed(cov), fixed(a), seed) for part, cov, a, seed in scan])
    rand_path = out / "val_19661_val_rand.csv"
    cov, alpha = ("0.10", "0.70"), ("0.35", "0.85")
    csv_file(rand_path, ["sample_id", "split", "cloud_seed", "coverage", "alpha_op"],
             ((sid, "validation", seed, draw(sid, seed, "coverage", *cov), draw(sid, seed, "alpha_op", *alpha))
              for seed in CLOUD_SEEDS for sid in sample_ids))
    lock = dict(
        split="validation", validation_rows=len(sample_ids), validation_manifest_sha256=VALIDATION_SHA,
        curve_jobs=27, heatmap_jobs=18, rand_rows=len(sample_ids)*len(CLOUD_SEEDS),
        excluded_anchor=[fixed(x) for x in ANCHOR], cloud_seeds=CLOUD_SEEDS,
        heatmap_seed=CLOUD_SEEDS[0], val_rand_ranges=dict(coverage=cov, alpha_op=alpha),
        val_rand_sampler="SHA-256 derived independent uniform draw per sample, cloud seed and field",
        official_test_accessed=False, files={p.name:sha(p) for p in (grid_path, rand_path)})
    (out / "scan_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name,digest in lock["files"].items()))
    print(json.dumps(lock, indent=2))

if __name__ == "__main__":
    main()

