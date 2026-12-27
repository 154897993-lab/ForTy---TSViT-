import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import eu_eval as experiment

root = experiment.root
output = root / "winter_spring_ablation"
output.mkdir(exist_ok=True)
experiment.out = output
weights_path = root / "zero_v1/weights.json"
weights = json.loads(weights_path.read_bytes())
assert set(weights) == set(experiment.names) and len(weights) == 9
for name, (path, digest, seed, normalization_digest) in weights.items():
    assert experiment.sha(Path(path).read_bytes()) == digest
    assert not experiment.E.M[name].training
print("GPU", experiment.E.torch.cuda.get_device_name(), "verified weights", len(weights), flush=True)

cohort_paths = {
    "original": root / "zero_v1",
    "expanded_aws": root / "four_season_expansion/held_out/zero_v1",
    "expanded_pc": root / "four_season_pc/held_out/zero_v1",
}
sites = {}
offsets = {}
for cohort, path in cohort_paths.items():
    plan = json.loads((path / "plan.json").read_bytes())
    for site_id, row in plan.items():
        assert site_id not in sites and set(row["clear"]) == set(experiment.K)
        if site_id == "0006336":
            continue
        official = json.loads((path / (site_id + ".json")).read_bytes())["metrics"]["clear"]
        sites[site_id] = (cohort, row, np.asarray(official)[:, :3])
        offsets.update(row.get("pc_offsets", {}))
original_offset = experiment.offset
experiment.offset = lambda url: offsets[url] if url in offsets else original_offset(url)
print("COHORTS", {c: sum(v[0] == c for v in sites.values()) for c in cohort_paths}, flush=True)

bands = "B02 B03 B04 B05 B06 B07 B08 B8A B11 B12".split()
scenarios = [("baseline", ()), ("winter_spring", (0, 1))]
for index, season in enumerate(("winter", "spring")):
    scenarios.append((season, (index,)))
    scenarios.extend((f"{season}_{band}", ((index, channel),)) for channel, band in enumerate(bands))

def measures(counts):
    tp, fp, fn = counts.T
    f1 = 200 * tp / (2 * tp + fp + fn)
    recall = 100 * tp / (tp + fn)
    return np.stack((f1, recall), axis=-1)

methods = ("A", "DualSup", "CACstar")
indices = [[experiment.names.index(f"{method}{seed}") for seed in (13, 14, 15)] for method in methods]
details, aggregate, provenance = [], {}, {}
for site_id, (cohort, row, official) in sorted(sites.items()):
    clear_row = {**row, "inputs": {day: row["inputs"][day] for day in row["clear"].values()}}
    images, _, labels, _ = experiment.load(clear_row)
    truth = labels > 0
    assert truth.any() and not truth.all()
    original = np.stack([images[row["clear"][season]] for season in experiment.K])
    counts = {}
    for start in range(0, len(scenarios), 4):
        batch = scenarios[start:start + 4]
        inputs = []
        for _, selection in batch:
            data = original.copy()
            for item in selection:
                data[item] = 0
            inputs.append(experiment.E.pad(data.reshape(40, 264, 264)))
        predictions = experiment.E.predict(np.stack(inputs))[:, :, :264, :264].astype(bool)
        for index, (name, _) in enumerate(batch):
            pred = predictions[:, index]
            tp = (pred & truth).sum(axis=(1, 2))
            counts[name] = np.stack((tp, pred.sum(axis=(1, 2)) - tp, truth.sum() - tp), axis=1)
    base = measures(counts["baseline"])
    official_difference = abs(base - measures(official)).max()
    assert official_difference < 0.1, (site_id, official_difference)
    provenance[site_id] = dict(cohort=cohort, group=row["group"], clear=clear_row["clear"],
                               inputs=clear_row["inputs"], official_max_delta_pp=float(official_difference))
    means = {}
    for name, count in counts.items():
        metrics = measures(count)
        means[name] = metrics[indices].mean(axis=1)
        for model, cm, score, changes in zip(experiment.names, count, metrics, metrics - base):
            details.append([site_id, cohort, row["group"], name, model, *cm, *score, *changes])
    aggregate[site_id] = means
    print(site_id, cohort, "F1", np.round(means["baseline"][:, 0], 2),
          "DualSup winter/spring deltas", np.round(
              [means[name][1, 0]-means["baseline"][1, 0] for name in ("winter", "spring")], 2), flush=True)

def report(segment):
    base = np.stack([aggregate[site]["baseline"] for site in segment])
    result = {"n": len(segment), "blocks": len({provenance[x]["group"] for x in segment}),
              "method_order": methods, "metric_order": ["F1", "recall"],
              "baseline": base.mean(axis=0).tolist(),
              "baseline_dualsup_f1_below_A_5pp": int((base[:, 1, 0] < base[:, 0, 0] - 5).sum()),
              "baseline_dualsup_recall_below_A_5pp": int((base[:, 1, 1] < base[:, 0, 1] - 5).sum()),
              "baseline_dualsup_f1_below_A_25pp": int((base[:, 1, 0] < base[:, 0, 0] - 25).sum()),
              "scenarios": {}}
    for name, _ in scenarios[1:]:
        changed = np.stack([aggregate[site][name] for site in segment])
        diff = changed - base
        dual = diff[:, 1]
        result["scenarios"][name] = {
            "mean_delta_pp": diff.mean(axis=0).tolist(),
            "dual_median_delta_pp": np.median(dual, axis=0).tolist(),
            "dual_sites_f1_plus5": [site for site, score in zip(segment, dual[:, 0]) if score >= 5],
            "dual_sites_f1_minus5": [site for site, score in zip(segment, dual[:, 0]) if score <= -5],
            "dual_sites_recall_plus5": [site for site, score in zip(segment, dual[:, 1]) if score >= 5],
            "dual_rescue_sites": [site for site, prev, now, delta in zip(segment, base, changed, dual)
                                  if prev[1, 0] <= prev[0, 0] - 5 and delta[0] >= 5 and delta[1] >= 5
                                  and now[1, 0] >= prev[0, 0] - 5],
        }
    return result

summary = {"all": report(list(sites))}
for cohort in cohort_paths:
    segment = [site for site in sites if provenance[site]["cohort"] == cohort]
    if segment:
        summary[cohort] = report(segment)
stream = io.StringIO(newline="")
writer = csv.writer(stream)
writer.writerow("site cohort geo_group scenario model tp fp fn f1_pct recall_pct f1_delta_pp recall_delta_pp".split())
writer.writerows(details)
archive = output / "results.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    bundle.writestr("per_site_seed.csv", stream.getvalue())
    bundle.writestr("summary.json", json.dumps(summary, indent=2, allow_nan=False))
    bundle.writestr("provenance.json", json.dumps(provenance, indent=2))
    bundle.write(weights_path, "weights.json")
    bundle.write(root / "winter_spring_ablation.py", "winter_spring_ablation.py")
receipt = experiment.put(archive.name, archive.read_bytes())
experiment.put("receipt.json", json.dumps(receipt).encode())
print("S3_RECEIPT", receipt, flush=True)
print("SUMMARY", json.dumps(summary["all"]), flush=True)
