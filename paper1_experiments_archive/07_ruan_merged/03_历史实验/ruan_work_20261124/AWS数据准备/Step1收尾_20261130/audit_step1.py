"""Verify the Step 1 evidence and freeze reproducible train/validation subsets."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "_source"
BUCKET = "paper1-forty-20261125-7a4c"
STAGING = f"s3://{BUCKET}/forty_v1/v72-staging-20261130/manifests/"
FROZEN = f"s3://{BUCKET}/forty_v1/v72-step2-data-20261130/manifests/"
SEED = "v72-draft-20261130"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_rows(tar, filename):
    with tar.extractfile(filename) as file:
        return list(csv.DictReader(line.decode("utf-8") for line in file))


def stratum(row):
    counts = [int(row[f"valid_class_{index}"]) for index in range(1, 9)]
    label = counts.index(max(counts)) + 1 if any(counts) else 0
    return row["block_id"], label


def replay(rows, count):
    groups = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    quotas = {key: divmod(len(value) * count, len(rows)) for key, value in groups.items()}
    remainder_order = sorted(groups, key=lambda key: (-quotas[key][1], key))
    extra = set(remainder_order[:count - sum(q[0] for q in quotas.values())])
    selected = []
    for key, group in groups.items():
        group.sort(key=lambda row: digest(f"{SEED}:{row['split']}:{row['sample_id']}".encode()))
        selected.extend(group[:quotas[key][0] + int(key in extra)])
    return sorted(selected, key=lambda row: (row["archive_key"], int(row["index_in_shard"])))


def audit_parent(rows, name, count):
    assert len(rows) == count
    assert len({row["sample_id"] for row in rows}) == count
    assert len({(row["archive_key"], row["index_in_shard"]) for row in rows}) == count
    for row in rows:
        assert row["split"] == name
        assert row["archive_key"].startswith(f"forty_v1/v72-staging-20261130/{name}/")
        assert row["block_id"] == f"{math.floor(float(row['lat']))}:{math.floor(float(row['lon']))}"
        assert re.fullmatch(r"[0-9a-f]{64}", row["npz_sha256"])


def subset_stats(rows):
    labels = Counter(stratum(row)[1] for row in rows)
    return {
        "count": len(rows),
        "archive_count": len({row["archive_key"] for row in rows}),
        "selected_npz_bytes": sum(int(row["npz_bytes"]) for row in rows),
        "block_count": len({row["block_id"] for row in rows}),
        "dominant_valid_class_counts": dict(sorted(labels.items())),
    }


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    with zipfile.ZipFile(sys.argv[1]) as package:
        assert package.testzip() is None
        names = package.namelist()
        assert len(set(names)) == len(names)
        root = names[0].split("/")[0] + "/"

        def read_file(name):
            paths = [path for path in names if path.endswith("/" + name)]
            assert len(paths) == 1, name
            return package.read(paths[0])

        def read_json(name):
            return json.loads(read_file(name))

        entries = re.findall(r"(?m)^([a-f0-9]{64})\s+\*?(.+?)\s*$", read_file("SHA256SUMS.txt").decode("utf-8-sig"))
        inventory = {name.strip().replace("\\", "/").removeprefix("./"): sha for sha, name in entries}
        assert len(inventory) == len(entries) == 38
        actual = {name.removeprefix(root) for name in names if not name.endswith("/") and not name.endswith("/SHA256SUMS.txt")}
        assert set(inventory) == actual
        for name, sha in inventory.items():
            assert digest(package.read(root + name)) == sha

        batch = read_json("cpu_verify_batch_report.json")
        cloud = read_json("v2_cloud_gate_report.json")
        visual = read_json("云v2_目视确认记录_20261130.json")
        pilot = read_json("dataset_manifest.json")
        assert len({report["cloud_haze_v2_sha256"] for report in (batch, cloud, visual, pilot)}) == 1
        assert batch["norm_stats_sha256"] == pilot["normalization"]["sha256"]
        health = [batch[f"{split}_batch_health"] for split in ("train", "val")]
        for h in health:
            assert h["passed"] and h["reflectance_O1_in_01"] and h["zscore_all_finite"]
            assert h["forest_B8_gt_B4_ratio"] > 0.9
            assert h["clean_z_at_O0_max_abs"] == h["cloud_z_at_O0_max_abs"] == 0
        isolation = batch["invalid_pixel_V0_isolation_test"]["groups"]
        assert len(isolation) == 7
        assert all(group["passed"] and all(value == 0 for key, value in group.items() if key != "passed")
                   for group in isolation.values())
        assert len([key for key in cloud if key.startswith("check_")]) == 5
        assert all(cloud[key]["passed"] for key in cloud if key.startswith("check_"))
        assert visual["status"] == "CONFIRMED_BY_TEAM_LEAD"
        assert len(visual["approved_figures"]) == 3
        for figure in visual["approved_figures"]:
            assert digest(read_file(figure["filename"])) == figure["sha256"]
        summaries = {group: read_json(f"{group}/run_summary.json") for group in ("DualSup", "CAC")}
        stage_train = read_json("stage_train_timing.json")
        stage_val = read_json("stage_val_timing.json")
        stage_range = read_json("stage_range_timing.json")
        assert stage_train["succeeded"] and stage_val["succeeded"] and stage_range["failures"] == 0
        assert stage_train["sha256_calls"] == 3000 and stage_val["sha256_calls"] == 2000
        transfer = sum(record["s3_response_body_bytes"] for record in (stage_train, stage_val, stage_range))
        payload = sum(record["sha256_bytes"] for record in (stage_train, stage_val))
        assert transfer == 56665383276 and payload == 5892545757
        commands = {}
        for name, summary in summaries.items():
            assert summary["group"] == name and summary["steps_completed"] == 200
            assert summary["seed"] == 20261113 and summary["batch_size"] == 32
            assert summary["precision"] == "float32" and summary["device"] == "cuda:0"
            assert [entry["global_step"] for entry in summary["history"]] == [94, 188, 200]
            assert pilot["git_commit"].startswith(summary["git_commit"])
            assert summary["cloud_haze_v2_sha256"] == pilot["cloud_haze_v2_sha256"]
            assert summary["norm_stats_sha256"] == pilot["normalization"]["sha256"]
            assert summary["train_manifest_sha256"] == pilot["manifests"]["train"]["sha256"]
            assert summary["val_manifest_sha256"] == pilot["manifests"]["validation"]["sha256"]
            tokens = shlex.split(read_file(f"{name}/command.sh").decode())
            assert tokens[tokens.index("--group") + 1] == name
            assert tokens[tokens.index("--workers") + 1] == "4"
            tokens[tokens.index("--group") + 1] = "GROUP"
            tokens[tokens.index("--output") + 1] = "OUTPUT"
            commands[name] = tokens
        assert commands["DualSup"] == commands["CAC"]
        checkpoints = read_file("checkpoints.sha256").decode().splitlines()
        assert len(checkpoints) == 4
        assert all(summary["best_pt_sha256"] in "\n".join(checkpoints) for summary in summaries.values())
        live_checkpoints = SOURCE / "gpu-checkpoints.sha256"
        if live_checkpoints.exists():
            key_hashes = lambda lines: {"/".join(path.split("/")[-2:]): sha for sha, path in map(str.split, lines)}
            assert key_hashes(live_checkpoints.read_text(encoding="ascii").splitlines()) == key_hashes(checkpoints)

    output = ROOT / "交付"
    output.mkdir(exist_ok=True)
    with tarfile.open(SOURCE / "cpu-evidence-from-s3.tgz") as tar:
        get = lambda name: tar.extractfile(name).read()
        receipt = json.loads(get("staging_acceptance.json"))
        checksums = {PurePosixPath(item["key"]).name: item for item in receipt["index_and_stats"]}
        assert len(checksums) == 6
        for name, expected in checksums.items():
            data = get(name)
            assert len(data) == expected["bytes"] and digest(data) == expected["sha256"]
        train = load_rows(tar, "train_manifest.csv")
        validation = load_rows(tar, "validation_manifest.csv")
        audit_parent(train, "train", 160191)
        audit_parent(validation, "validation", 19661)
        assert not ({row["sample_id"] for row in train} & {row["sample_id"] for row in validation})
        norm_bytes = get("norm_stats_train160k_staging.json")
        norm = json.loads(norm_bytes)
        assert norm["split"] == "train"
        for field in ("count", "mean", "std"):
            assert len(norm[field]) == 4 and all(len(row) == 10 for row in norm[field])
            assert all(math.isfinite(value) for row in norm[field] for value in row)
        assert all(value > 0 for field in ("count", "std") for row in norm[field] for value in row)
        assert digest(norm_bytes) == pilot["normalization"]["sha256"]
        train_20k = load_rows(tar, "train_20k_DRAFT.csv")
        candidates = [
            ("train_20k_DRAFT.csv", "train_20k.csv", "train_manifest.csv", train, 20000),
            ("val_2000_DRAFT.csv", "val_2000.csv", "validation_manifest.csv", validation, 2000),
            ("train_3k_DRAFT.csv", None, "train_20k_DRAFT.csv", train_20k, 3000),
        ]
        frozen = {}
        sampled_ids = {}
        for name, final, parent, all_rows, count in candidates:
            rows = load_rows(tar, name)
            assert rows == replay(all_rows, count), name
            sampled_ids[count] = {row["sample_id"] for row in rows}
            if final:
                data = get(name)
                (output / final).write_bytes(data)
                frozen[final] = {
                    **subset_stats(rows),
                    "bytes": len(data),
                    "sha256": digest(data),
                    "staging_source": STAGING + name,
                    "frozen_s3_uri": FROZEN + final,
                    "parent_manifest": STAGING + parent,
                    "parent_manifest_sha256": checksums[parent]["sha256"],
                }
        assert sampled_ids[3000] <= sampled_ids[20000]
        assert not (sampled_ids[2000] & sampled_ids[20000])
        assert pilot["manifests"]["train"]["sha256"] == checksums["train_3k_DRAFT.csv"]["sha256"]
        assert pilot["manifests"]["validation"]["sha256"] == frozen["val_2000.csv"]["sha256"]
        pastis = json.loads(get("archive_report.json"))
        assert pastis["patches"] == 2433
        assert pastis["folds"] == {"1": 487, "2": 494, "3": 474, "4": 482, "5": 496}
        probe = json.loads(get("maja_probe_patch10000.json"))
        (output / "norm_stats.json").write_bytes(norm_bytes)
        save_json(output / "PASTIS归档回执.json", pastis)
        save_json(output / "MAJA目录查询回执.json", probe)

    with (ROOT.parent / "maja_catalog_matches.csv").open(encoding="utf-8", newline="") as file:
        matches = list(csv.DictReader(file))
    with (ROOT.parent / "maja_candidate_frames.csv").open(encoding="utf-8", newline="") as file:
        frames = Counter((row["tile"], row["acquisition_date"]) for row in csv.DictReader(file))
    keys = [(row["tile"], row["acquisition_date"]) for row in matches]
    assert len(set(keys)) == len(keys) == len(frames) == 162 and set(keys) == set(frames)
    scene_counts = Counter(row["status"] for row in matches)
    assert scene_counts == {"single_catalog_match": 145, "no_catalog_match": 17}
    matched_frames = sum(frames[key] for key, row in zip(keys, matches) if int(row["product_count"]) == 1)
    assert matched_frames == 88889 and sum(frames.values()) == 99311
    save_json(output / "MAJA小样结论.json", {
        "status": "catalog_only_blocked_at_download",
        "scene_counts": dict(scene_counts),
        "frames_with_unique_catalog_candidate": matched_frames,
        "frames_total": sum(frames.values()),
        "actual_mask_pairs_verified": 0,
        "sample": {"pastis_patch": 10000, "tile": "T30UXV", "date": "2018-09-29"},
        "live_retry": {"http": "000", "downloaded_bytes": 0, "curl_exit": 56, "error": "Connection reset by peer"},
        "scope": "PASTIS Step 4 real-cloud validation only",
    })
    save_json(output / "dataset_manifest.json", {
        "version": "20261130",
        "protocol": "P1 v7.2",
        "status": "DATA_FROZEN_STEP2A_RELEASE_PENDING",
        "sampling": {"method": "Hamilton by 1-degree geographic block and dominant valid class", "seed": SEED},
        "manifests": frozen,
        "normalization": {"filename": "norm_stats.json", "fit_split": "train", "shape": [4, 10],
                          "sha256": digest(norm_bytes), "source": STAGING + "norm_stats_train160k_staging.json",
                          "frozen_s3_uri": FROZEN + "norm_stats.json"},
        "final_three_epochs_selection_manifest": {"s3_uri": STAGING + "validation_manifest.csv",
                                                   "samples": 19661, "sha256": checksums["validation_manifest.csv"]["sha256"]},
        "official_test_accessed": False,
        "official_test_lock_independently_verified": False,
    })
    save_json(output / "Step1核验数据.json", {
        "input_zip": Path(sys.argv[1]).name,
        "verified_zip_files": len(inventory),
        "source_checksums": checksums,
        "batch_health": health,
        "invalid_pixel_isolation": isolation,
        "cloud_automated_checks": cloud,
        "visual_approval": visual,
        "gpu_run_summaries": summaries,
        "gpu_data_staging": {"s3_read_bytes": transfer, "selected_npz_verified_bytes": payload, "wall_seconds": 388},
        "training_role_has_test_access_lock_evidence": False,
        "gpu_weight_bytes_independently_hashed": live_checkpoints.exists(),
        "folders_used": ["train", "validation", "pastis-v72"],
        "official_test_accessed": False,
    })
    print(json.dumps({"frozen": frozen, "maja": dict(scene_counts), "pastis": pastis}, ensure_ascii=True))


if __name__ == "__main__":
    main()
