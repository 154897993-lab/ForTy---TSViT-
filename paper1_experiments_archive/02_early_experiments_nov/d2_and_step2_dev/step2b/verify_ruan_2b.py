"""Post-run QA for Ruan's Step 2B side (G/DualSup + A+R, seeds 20261114/15).

Usage: python verify_ruan_2b.py [--root-prefix /home/ubuntu/paper1-v72]
Exit code 0 only when every check passes. No training, no inference.
"""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT = "c508076"
EXPECTED_INIT = {
    20261114: {"initial_trunk_sha256": "b24adc26a06d9e3867313b9863a77bdfef3aae4e285332564be61b7583e58134",
               "initial_head_sha256": "368f3fce41f26f53cd574ae8fc626e6634a13f02c2c4a7c6ca5123d839834967"},
    20261115: {"initial_trunk_sha256": "d9bf2d0614313859dd417078f9a3f3beb7691bb6a210b4ec0e908b5e2de5eaa2",
               "initial_head_sha256": "665688d2db2664eb1e5c13f72bfcc477d255eacf35b4c4dc679e09f0f8c86214"},
}
EXPECTED_HASHES = {
    "train_manifest_sha256": "f854b2e2c65461cec2f043d57249310fae7cd681a6c70a12dd592a4e90af9229",
    "monitor_val_manifest_sha256": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
    "select_val_manifest_sha256": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
    "norm_stats_sha256": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
    "cloud_haze_v2_sha256": "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
}
CLASSES = ("natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_eval(summary, group, seed, where):
    assert summary["group"] == group and summary["train_seed"] == seed, where
    assert summary["samples"] == 19661 and summary["split"] == "validation", where
    assert summary["official_test_accessed"] is False, where
    assert summary["val_manifest_sha256"] == EXPECTED_HASHES["select_val_manifest_sha256"], where
    assert summary["cloud_haze_v2_sha256"] == EXPECTED_HASHES["cloud_haze_v2_sha256"], where
    assert summary["norm_stats_sha256"] == EXPECTED_HASHES["norm_stats_sha256"], where
    assert summary["F_cloud"] is not None and len(summary["scenarios"]) == 10, where
    for key, row in summary["scenarios"].items():
        assert set(row["classes"]) == set(CLASSES), f"{where}: {key} classes"
        assert len(row["confusion"]) == 9 and all(len(r) == 9 for r in row["confusion"]), f"{where}: {key} confusion"
        assert sum(row["classes"][c]["support"] for c in CLASSES) == row["valid_pixels"], f"{where}: {key} support"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-prefix", type=Path, default=Path("/home/ubuntu/paper1-v72"))
    args = parser.parse_args()
    rows = []
    for seed in (20261114, 20261115):
        root = args.root_prefix / f"step2b_seed{seed}"
        a_eval = load(root / "eval/A/eval_summary.json")
        for group in ("G", "DualSup"):
            run = load(root / "train" / group / "run_summary.json")
            where = f"seed {seed} {group}"
            assert run["training_completed"] and run["last_completed_epoch"] == 25, where
            assert run["seed"] == seed and run["group"] == group and run["git_commit"] == COMMIT, where
            assert len(run["history"]) == 25 and all(r["steps_in_epoch"] > 0 for r in run["history"]), where
            assert run["selected_last3_epoch"] in (23, 24, 25), where
            assert run["initial_trunk_sha256"] == EXPECTED_INIT[seed]["initial_trunk_sha256"], where
            assert run["initial_head_sha256"] == EXPECTED_INIT[seed]["initial_head_sha256"], where
            assert sha256(root / "train" / group / "best.pt") == run["best_pt_sha256"], where
            for key, digest in EXPECTED_HASHES.items():
                assert run[key] == digest, f"{where}: {key}"
            ev = load(root / "eval" / group / "eval_summary.json")
            check_eval(ev, group, seed, where)
            scg = load(root / "eval" / "SCG" / group / "scg_interface_check.json")
            assert scg["passed"] and scg["zero_finetuning"], where
            assert scg["mean_forest_macro_f1_across_cloud_seeds"] is not None, where
            rows.append((seed, group, run["selected_last3_epoch"], ev["scenarios"]["S0"]["forest_macro_f1"],
                         ev["F_cloud"], scg["mean_forest_macro_f1_across_cloud_seeds"], run["best_pt_sha256"]))
        ar = load(root / "eval/A_plus_R/eval_summary.json")
        where = f"seed {seed} A+R"
        assert ar["group"] == "A+R" and ar["train_seed"] == seed and ar["samples"] == 19661, where
        assert ar["s0_source"] == "cache" and ar["s0_cache_predictions_verified"] is True, where
        assert ar["scenarios"]["S0"]["forest_macro_f1"] == a_eval["scenarios"]["S0"]["forest_macro_f1"], where
        assert ar["checkpoint_sha256"] == a_eval["checkpoint_sha256"], where
        rows.append((seed, "A+R", "-", ar["scenarios"]["S0"]["forest_macro_f1"], ar["F_cloud"], None,
                     ar["checkpoint_sha256"]))
    print("seed group sel S0 F_cloud SCG best_sha")
    for row in rows:
        print(row[0], row[1], row[2], *[round(x, 6) if isinstance(x, float) else x for x in row[3:]])
    print("ALL_CHECKS_PASSED")


if __name__ == "__main__":
    main()
