"""Recompute Step 2A validation F1 and paired intervals from packaged counts."""

from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def components(matrix):
    return np.stack((np.diagonal(matrix, axis1=-2, axis2=-1), matrix.sum(-1), matrix.sum(-2)), -1)[..., 1:4, :]


def scores(counts):
    tp, support, predicted = np.moveaxis(counts, -1, 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp, dtype=float), where=support+predicted > 0)
    per_seed = np.where((support > 0).all(-1), f1.mean(-1), np.nan)
    cloudy = per_seed[..., 1:].reshape(*per_seed.shape[:-1], 3, 3).mean(-1)
    return np.concatenate((per_seed[..., :1], cloudy, cloudy.mean(-1, keepdims=True)), -1)


def main():
    out = Path(__file__).resolve().parent
    previous = out.parent
    frozen = json.loads((previous / "Step1收尾_20261130" / "交付" / "dataset_manifest.json").read_text(encoding="utf8"))
    validation = (previous / "Step2A_CPU验收" / "_data" / "validation_manifest.csv").read_bytes()
    assert sha(validation) == frozen["final_three_epochs_selection_manifest"]["sha256"]
    reference_tiles = {r["sample_id"]: r["block_id"] for r in rows(validation)}
    expected = {
        "train_manifest_sha256": frozen["manifests"]["train_20k.csv"]["sha256"],
        "monitor_val_manifest_sha256": frozen["manifests"]["val_2000.csv"]["sha256"],
        "select_val_manifest_sha256": sha(validation),
        "norm_stats_sha256": frozen["normalization"]["sha256"],
    }
    result = {}
    with zipfile.ZipFile(sys.argv[1]) as z:
        assert z.testzip() is None
        names = [n for n in z.namelist() if not n.endswith("/")]
        assert len(names) == len(set(names))
        root = names[0].split("/")[0] + "/"
        checks = dict((n, h) for h, n in (l.split(maxsplit=1) for l in z.read(root+"SHA256SUMS.txt").decode("utf8").splitlines() if l.strip()))
        assert {root+n for n in checks} == set(names)-{root+"SHA256SUMS.txt"}
        assert all(sha(z.read(root+n)) == digest for n, digest in checks.items())
        result["verified_zip_files"] = len(checks)
        data_root = next(n for n in names if n.endswith("/phase2_summary.json")).removesuffix("phase2_summary.json")
        read = lambda n: z.read(data_root+n)
        load = lambda n: json.loads(read(n))
        remote = load("remote_assets.json")
        phase = load("phase2_summary.json")
        parity = load("logs/parity/step2a_parity_check.json")
        assert phase["git_commit"] == parity["git_commit"] and not phase["official_test_accessed"]
        assert not phase["step2b_started"] and parity["passed"] and not parity["official_test_accessed"]
        groups = ("A", "G", "DualSup", "CAC")
        summaries = {g: load(f"train/{g}/run_summary.json") for g in groups}
        selections = {}
        for g, train in summaries.items():
            assert all(train[k] == h for k, h in expected.items())
            assert train["training_config"] == summaries["CAC"]["training_config"]
            assert all(train[k] == h for k, h in parity["initialization"][g].items())
            assert phase["git_commit"].startswith(train["git_commit"])
            assert train["cloud_haze_v2_sha256"] == parity["cloud_haze_v2_sha256"]
            assert train["seed"] == 20261113 and train["training_completed"] and train["steps_completed"] == 15625
            assert len(train["history"]) == 25
            for epoch, row in enumerate(train["history"], 1):
                assert (row["epoch"], row["global_step"], row["steps_in_epoch"]) == (epoch, epoch*625, 625)
                assert np.isfinite(row["mean_loss"])
            candidates = train["last3_select_s0_scores"]
            assert [c["epoch"] for c in candidates] == [23, 24, 25]
            for c in candidates:
                epoch = c["epoch"]
                assert c["candidate_sha256"] == remote[f"train/{g}/epoch_{epoch}.pt"]["sha256"]
                assert c["s0_forest_macro_f1"] == train["history"][epoch-1]["select_s0_forest_macro_f1"]
            selected = max(candidates, key=lambda c: (c["s0_forest_macro_f1"], -c["epoch"]))["epoch"]
            assert selected == train["selected_last3_epoch"] == phase["metrics"][g]["selected_last3_epoch"]
            assert train["best_pt_sha256"] == remote[f"train/{g}/best.pt"]["sha256"] == phase["metrics"][g]["best_pt_sha256"]
            selections[g] = selected
        index = list(rows(read("eval/A/S0_predictions/index.csv")))
        assert len(index) == len(reference_tiles) == 19661
        assert {r["sample_id"]:r["block_id"] for r in index} == reference_tiles
        assert sha(read("eval/A/S0_predictions/index.csv")) == remote["eval/A/S0_predictions"]["index_sha256"]
        assert sha(read("eval/A/S0_predictions/provenance.json")) == remote["eval/A/S0_predictions"]["provenance_sha256"]

        scenes = ("S0", "S1", "S2", "S3", "F_cloud")
        matrices, recomputed = {}, {}
        ref_blocks = sorted(set(reference_tiles.values()))
        for g in (*groups, "A_plus_R"):
            name = g.replace("_plus_", "+")
            j = load(f"eval/{g}/eval_summary.json")
            assert j["samples"] == len(reference_tiles) and j["split"] == "validation" and not j["official_test_accessed"]
            assert j["train_seed"] == 20261113 and j["val_manifest_sha256"] == sha(validation)
            assert j["checkpoint_sha256"] == summaries["A" if g=="A_plus_R" else g]["best_pt_sha256"]
            assert j["eval_cloud_seeds"] == [20261201, 20261202, 20261203]
            by_key = {(r["block_id"], r["scene"]+(":"+r["cloud_seed"] if r["cloud_seed"] else "")):json.loads(r["confusion"])
                      for r in rows(read(f"eval/{g}/block_confusions.csv"))}
            keys = sorted(j["scenarios"])
            assert len(by_key) == len(ref_blocks)*len(keys)
            matrix = np.array([[by_key[b,k] for k in keys] for b in ref_blocks])
            assert (matrix >= 0).all() and (matrix[...,0,:]==0).all() and (matrix[...,:,0]==0).all()
            assert all(np.array_equal(a, j["scenarios"][k]["confusion"]) for k,a in zip(keys,matrix.sum(0)))
            values = scores(components(matrix).sum(0))
            recomputed[name] = dict(zip(scenes, values.tolist()))
            assert np.allclose(values, [phase["metrics"][name][k] for k in scenes], atol=1e-12, rtol=0)
            matrices[g] = matrix
            if g == "A_plus_R":
                assert j["s0_source"]=="cache" and j["s0_cache_predictions_verified"]
                assert np.array_equal(matrix[:,0], matrices["A"][:,0])
            else:
                scg = load(f"eval/SCG/{g}/scg_interface_check.json")
                assert scg["passed"] and scg["zero_finetuning"] and scg["samples"] == 19661
                assert scg["split"]=="validation" and not scg["official_test_accessed"]
                assert scg["val_manifest_sha256"] == sha(validation) and scg["checkpoint_sha256"] == train_hash(summaries[g])
                score = np.mean([v["forest_macro_f1"] for v in scg["metrics"].values()])
                assert abs(score-phase["metrics"][g]["SCG"]) < 1e-12
                recomputed[g]["SCG"] = float(score)

        cac, dual = matrices["CAC"], matrices["DualSup"]
        assert np.array_equal(cac.sum(-1),dual.sum(-1))
        counts = np.stack((components(cac),components(dual)),1).astype(float)
        n = len(ref_blocks)
        rng = np.random.default_rng(20261113)
        deltas = []
        for start in range(0,2000,32):
            w = rng.multinomial(n,np.full(n,1/n),size=min(32,2000-start))
            samples = scores((w@counts.reshape(n,-1)).reshape(-1,*counts.shape[1:]))
            deltas.append(100*(samples[:,0]-samples[:,1]))
        ci = np.nanquantile(np.concatenate(deltas), [.025,.975],axis=0).T
        paired = load("eval/paired_CAC_vs_DualSup/paired_bootstrap.json")
        assert paired["blocks"] == n and paired["repeats"] == 2000
        for i,k in enumerate(scenes):
            point = 100*(recomputed["CAC"][k] - recomputed["DualSup"][k])
            assert abs(point-paired["results"][k]["delta_pp"]) < 1e-10
            assert np.allclose(ci[i],paired["results"][k]["ci95_pp"],atol=1e-10,rtol=0)

        fig_data = "eval/perm4_Fig3_"
        for name in ("fig3_points.csv","perm4_whole_tile_f1.csv","perm4_blocks.csv","perm4_tiles.csv"):
            assert read(fig_data+"en/"+name)==read(fig_data+"zh/"+name)
        fig = load(fig_data+"en/perm4_summary.json")
        assert fig["tiles"]==19661 and fig["split"]=="validation" and not fig["official_test_accessed"]
        totals = defaultdict(lambda: np.zeros(4))
        for row in rows(read(fig_data+"en/perm4_blocks.csv")):
            totals[row["group"]] += [float(row[k]) for k in ("pair_pixels","sum_nll_k4","sum_nll_k3","sum_nll_k2")]
        for row in rows(read(fig_data+"en/fig3_points.csv")):
            total = totals[row["group"]]
            assert abs(total[5-int(row["unaffected_seasons"])]/total[0] - float(row["mean_nll"])) < 1e-10
        result.update({"source_zip":Path(sys.argv[1]).name, "training_runs":4, "steps_per_run":15625,
                       "selected_epochs":selections,"validation_tiles":19661,"metrics":recomputed,
                       "paired_bootstrap":paired,"scg_delta_pp":100*(recomputed["CAC"]["SCG"]-recomputed["DualSup"]["SCG"]),
                       "fig3_nll_points_recomputed":9,"wall_hours":phase["whole_workload_wall_seconds"]/3600,
                       "official_test_accessed":False,"weights_verified": "receipt hash cross-check only"})
    (out/"复核结果.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(json.dumps(result,ensure_ascii=True))


def train_hash(summary):
    return summary["best_pt_sha256"]


if __name__ == "__main__":
    main()
