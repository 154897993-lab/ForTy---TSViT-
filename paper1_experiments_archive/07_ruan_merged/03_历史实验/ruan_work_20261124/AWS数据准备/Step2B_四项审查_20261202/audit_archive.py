"""Recompute the four-point review from the existing Step 2A validation archive."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from perclass_export import FOREST, export


OUT = Path(__file__).resolve().parent
GROUPS = ("A", "G", "DualSup", "CAC")


def csv_write(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checklist", type=Path)
    args = parser.parse_args()
    source = args.checklist.read_bytes()
    wrong = "用三类 F1 按支持量加权回算，必须等于原 Macro F1，容差 1e-6。".encode("utf-8")
    right = "用 natural / planted / tree_crops 三类 F1 的等权算术平均回算，必须等于原 Macro F1（绝对容差 1e-6）。".encode("utf-8")
    assert source.count(wrong) == 1 and wrong in source.splitlines()[24]
    (OUT / "P1_2B窗口期任务清单_第25行勘误版.md").write_bytes(source.replace(wrong, right, 1))

    with zipfile.ZipFile(args.archive) as z, tempfile.TemporaryDirectory() as tmp:
        base = next(n.removesuffix("phase2_summary.json") for n in z.namelist() if n.endswith("/phase2_summary.json"))
        read = lambda name: z.read(base + name)
        load = lambda name: json.loads(read(name))
        parsed = []
        for group in (*GROUPS, "A_plus_R"):
            local = Path(tmp) / f"{group}.json"
            local.write_bytes(read(f"eval/{group}/eval_summary.json"))
            parsed.extend(export(local, OUT / "runs", "2A"))
        assert len(parsed) == 50
        gaps = []
        lost = []
        for row in parsed:
            metrics = [row["classes"][name] for name in FOREST]
            weighted = sum(m["f1"] * m["support"] for m in metrics) / sum(m["support"] for m in metrics)
            case = (row["group"], row["scene"], row["cloud_seed"])
            gaps.append((abs(weighted-row["forest_macro_f1_original"]), case))
            lost.append(sum(m["support"]-sum(r) for m,r in zip(metrics,row["forest_confusion_3x3"]["counts"])))
        max_macro_error = max(row["abs_error"] for row in parsed)
        assert max_macro_error <= 1e-6 and min(lost) > 0
        worst = max(gaps, key=lambda item:item[0])

        scg = {group:load(f"eval/SCG/{group}/scg_interface_check.json") for group in GROUPS}
        for item in scg.values():
            assert item["official_test_accessed"] is False and item["split"] == "validation"
            assert item["zero_finetuning"] and item["samples"] == 19661
            assert item["scenario"] == "one independent cloudy season; not an S1/S2/S3 replica"
            assert item["scg_commit"] == scg["CAC"]["scg_commit"]
        scg_rows = []
        for seed in scg["CAC"]["eval_cloud_seeds"]:
            records = {group: r["metrics"][str(seed)]["forest_macro_f1"] for group,r in scg.items()}
            scg_rows.append({"scenario":"SCG_1season","cloud_seed":seed, **records,
                             "CAC_minus_DualSup_pp":100*(records["CAC"]-records["DualSup"])})
        scg_delta = float(np.mean([row["CAC_minus_DualSup_pp"] for row in scg_rows]))
        assert abs(scg_delta - 100 * (scg["CAC"]["mean_forest_macro_f1_across_cloud_seeds"]
                   - scg["DualSup"]["mean_forest_macro_f1_across_cloud_seeds"])) < 1e-10
        csv_write("SCG_首种子_分云种子.csv", scg_rows)

        fig = load("eval/perm4_Fig3_en/perm4_summary.json")
        assert fig["split"] == "validation" and fig["official_test_accessed"] is False
        by_block = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
        fig_csv = read("eval/perm4_Fig3_en/perm4_blocks.csv")
        assert fig_csv == read("eval/perm4_Fig3_zh/perm4_blocks.csv")
        for row in csv.DictReader(io.StringIO(fig_csv.decode("utf-8"))):
            by_block[row["block_id"]][row["group"]] += [
                int(row["pair_pixels"]), *[float(row[f"sum_nll_k{k}"]) for k in (4,3,2)]]
        b = np.array([[by_block[block][group] for group in ("DualSup","CAC")] for block in sorted(by_block)])
        b = b[b[:,0,0] > 0]
        assert np.array_equal(b[:,0,0],b[:,1,0])
        count = b[:,0,0]
        totals = b[:,1,1:]-b[:,0,1:]
        point = totals.sum(0)/count.sum()
        boot = fig["bootstrap"]
        n = len(count)
        assert n == boot["blocks"] and count.sum() == fig["pair_pixels_across_cloud_seeds"]
        rng = np.random.default_rng(boot["seed"])
        samples = []
        for start in range(0,boot["repeats"],32):
            w = rng.multinomial(n,np.full(n,1/n),size=min(32,boot["repeats"]-start))
            support = w@count
            valid = support>0
            samples.extend((w@totals)[valid]/support[valid,None])
        ci = np.quantile(samples,[.025,.975],axis=0).T
        assert np.allclose(point,boot["cac_minus_dualsup_nll"],rtol=0,atol=1e-10)
        assert np.allclose(ci,boot["cac_minus_dualsup_ci95"],rtol=0,atol=1e-10)
        csv_write("Fig3_配对DeltaNLL.csv", [
            {"unaffected_seasons":k,"CAC_minus_DualSup_mean_nll":float(point[i]),
             "ci95_low":float(ci[i,0]),"ci95_high":float(ci[i,1]),"spatial_blocks":n,"repeats":len(samples)}
            for i,k in enumerate((4,3,2))])
        whole = defaultdict(list)
        for row in fig["whole_tile_f1_per_seed"]:
            cm = np.asarray(row["confusion"])
            f1 = float(np.mean(2*np.diag(cm)[1:4]/(cm.sum(0)+cm.sum(1))[1:4]))
            assert abs(f1-row["forest_macro_f1"])<1e-12
            whole[(row["group"],row["overlap"])].append(f1)
        for row in fig["whole_tile_f1"]:
            runs = whole[row["group"],row["overlap"]]
            assert len(runs)==3 and abs(np.mean(runs)-row["mean_forest_macro_f1"])<1e-12
        csv_write("Fig3_高低重叠整图MacroF1.csv", fig["whole_tile_f1"])

        epochs = []
        for group in GROUPS:
            train = load(f"train/{group}/run_summary.json")
            scores = {row["epoch"]:row["s0_forest_macro_f1"] for row in train["last3_select_s0_scores"]}
            epochs.append({"group":group,**{f"S0_epoch_{e}":scores[e] for e in (23,24,25)},
                           "epoch24_minus_epoch23_pp":100*(scores[24]-scores[23]),
                           "epoch25_minus_epoch24_pp":100*(scores[25]-scores[24]),
                           "epoch25_minus_epoch23_pp":100*(scores[25]-scores[23])})
        csv_write("2A_末三轮晴空F1复核.csv", epochs)
        hashes = json.loads((OUT / "checkpoint_tensor_check.json").read_text(encoding="utf-8"))
        remote = load("remote_assets.json")
        for group in GROUPS:
            assert hashes[group]["equal_state_dict"]
            assert all(remote[f"train/{group}/{name}"]["sha256"]==sha
                       for name,sha in hashes[group]["file_sha256"].items())

    result = {
        "task_list_change": {"line":25, "source_sha256":hashlib.sha256(source).hexdigest()},
        "perclass_receipts":len(parsed),"max_equal_weight_macro_f1_abs_error":max_macro_error,
        "worst_weighted_macro_error":worst[0],"worst_weighted_macro_case":worst[1],
        "min_valid_pixels_predicted_outside_3x3":min(lost),
        "scg":{"scenario":"SCG_1season","delta_pp":scg_delta,"block_ci_available":False,
               "scg_commit":scg["CAC"]["scg_commit"],"per_cloud_seed":scg_rows},
        "fig3":{"unaffected_seasons":[4,3,2],"cac_minus_dualsup_nll":point.tolist(),
                "ci95":ci.tolist(),"whole_tile_f1":fig["whole_tile_f1"]},
        "epochs23_to25":epochs,"state_dict_equal_all_four":True,
        "official_test_accessed":False,
    }
    (OUT/"audit_result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
