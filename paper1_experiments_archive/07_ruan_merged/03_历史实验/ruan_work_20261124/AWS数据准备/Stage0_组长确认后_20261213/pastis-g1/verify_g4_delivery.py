"""Recompute Table 4 from the test confusion matrices in a delivery ZIP."""

import csv
import hashlib
import io
import json
import math
import statistics
import sys
import zipfile
from collections import defaultdict


def verify(archive):
    expected = {}
    for line in archive.read("SHA256SUMS.txt").decode().splitlines():
        digest, name = line.split("  ", 1)
        assert name not in expected
        expected[name] = digest
    assert set(expected) == set(archive.namelist()) - {"SHA256SUMS.txt"}
    for name, digest in expected.items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    access = json.loads(archive.read("test_access_receipt.json"))
    assert access["frozen_weights_sha256"] == expected["frozen_weights.json"]
    assert access["selection_from_test"] is False and access["forty_test_20148_accessed"] is False
    roster = json.loads(archive.read("frozen_weights.json"))
    groups = defaultdict(list)
    folds = {}
    assert len(roster) == 10
    for item in roster:
        group, fold = item["group"], item["fold"]
        result = json.loads(archive.read(f"{item['name']}/test_result.json"))
        assert result["group"] == group and result["fold"] == fold and result["run_id"] == access["run_id"]
        assert result["checkpoint_sha256"] == item["best_sha256"]
        key = tuple(result[name] for name in ("patches", "test_manifest_sha256"))
        assert folds.setdefault(fold, key) == key
        for view, values in result["views"].items():
            matrix = values["confusion"]
            crop_iou, crop_f1 = [], []
            support = correct = 0
            for i in range(1, 19):
                true = sum(matrix[i])
                if true:
                    tp = matrix[i][i]
                    predicted = sum(row[i] for row in matrix)
                    crop_iou.append(tp / (true + predicted - tp))
                    crop_f1.append(2 * tp / (true + predicted))
                    support += true
                    correct += tp
            metric = dict(miou=statistics.mean(crop_iou), macro_f1=statistics.mean(crop_f1), pixel_accuracy=correct / support)
            assert values["crop_pixels"] == support
            for name, value in metric.items():
                assert math.isclose(values[name], value, abs_tol=1e-12)
                groups[(group, view, name)].append(value)
    assert set(folds) == set(range(1, 6)) and sum(item[0] for item in folds.values()) == 2433
    table = list(csv.DictReader(io.StringIO(archive.read("Table4_mean_sd.csv").decode())))
    assert len(table) == len(groups) == 12
    for row in table:
        values = groups[(row["group"], row["view"], row["metric"])]
        assert len(values) == int(row["folds"]) == 5
        assert math.isclose(float(row["mean"]), statistics.mean(values), abs_tol=1e-12)
        assert math.isclose(float(row["sample_sd"]), statistics.stdev(values), abs_tol=1e-12)


if __name__ == "__main__":
    with zipfile.ZipFile(sys.argv[1]) as archive:
        verify(archive)
    print("Table 4 checksums and five-fold metrics reproduced")
