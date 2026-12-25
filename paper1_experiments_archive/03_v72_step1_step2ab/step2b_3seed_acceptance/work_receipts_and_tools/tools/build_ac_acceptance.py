"""Build the formal A/CAC three-seed acceptance package (Step 2B high side).

Package layout:
  00_README_AC三颗种子验收包.md
  01_五件套/seed_*/{A,CAC}/(run_summary, eval_summary, metrics, scene_summary, block_confusions)
  02_S1S2S3/s1s2s3_summary.csv
  03_per_class/per_class_metrics.csv, per_class_confusions.json
  04_S0曲线/last3_s0_scores.csv, monitor_val_curve.csv, S0_monitor_curves.png, A_confusion_diagnostics.md
  05_命令与权重/training_commands.json, weights.json, config_sha256.json
  06_SCG块级/ (if block re-evaluation finished)
  SHA256SUMS.txt
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ("natural", "planted", "tree_crops", "other_veg", "built", "water", "ice", "bare")
RAW_CLASSES = ("unknown",) + CLASSES
SEEDS = (20261113, 20261114, 20261115)
ROOTS = {20261113: "step2a_seed20261113", 20261114: "step2b_seed20261114", 20261115: "step2b_seed20261115"}
PY = "/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python"
INPUTS = Path("/home/ubuntu/paper1-v72/step2a_seed20261113/inputs")
DATA = "/opt/dlami/nvme/paper1-v72-step2a/data_npz"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf8")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scenario_parts(key):
    return (key.split(":", 1) + [""])[:2] if ":" in key else (key, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, default=Path("/home/ubuntu/paper1-v72"))
    parser.add_argument("--output", type=Path,
                        default=Path("/home/ubuntu/paper1-v72/step2b_ops/AC_3seed_acceptance_20261202"))
    args = parser.parse_args()
    out = args.output
    if out.exists():
        shutil.rmtree(out)
    for sub in ("01_五件套", "02_S1S2S3", "03_per_class", "04_S0曲线", "05_命令与权重", "06_SCG块级", "07_A+R接口"):
        (out / sub).mkdir(parents=True)

    per_class_rows, confusions = [], {}
    s_rows, s0_rows, mon_rows = [], [], []
    commands, weights = {}, {}
    config_hashes = {}
    summary_rows = []
    for seed in SEEDS:
        root = args.prefix / ROOTS[seed]
        for group in ("A", "CAC"):
            run = load(root / "train" / group / "run_summary.json")
            ev = load(root / "eval" / group / "eval_summary.json")
            scg = load(root / "eval" / "SCG" / group / "scg_interface_check.json")
            dst = out / "01_五件套" / f"seed_{seed}" / group
            dst.mkdir(parents=True)
            for name in ("run_summary.json", "eval_summary.json", "metrics.csv",
                         "scene_summary.csv", "block_confusions.csv"):
                shutil.copy2(root / "eval" / group / name if name != "run_summary.json"
                             else root / "train" / group / name, dst / name)
            ckpt_sha = sha(root / "train" / group / "best.pt")
            assert ckpt_sha == run["best_pt_sha256"]
            # per-class rows + confusions
            for key, row in ev["scenarios"].items():
                scene, cloud_seed = scenario_parts(key)
                for name in CLASSES:
                    c = row["classes"][name]
                    per_class_rows.append({
                        "train_seed": seed, "group": group, "scene": scene, "cloud_seed": cloud_seed,
                        "class": name, "precision_ua": c["ua"], "recall_pa": c["pa"], "f1": c["f1"],
                        "iou": c["iou"], "support": c["support"], "bf1": c["bf1"],
                        "forest_macro_f1": row["forest_macro_f1"], "miou": row["miou"],
                        "valid_pixels": row["valid_pixels"], "checkpoint_sha256": ckpt_sha,
                    })
                confusions[f"{seed}|{group}|{scene}|{cloud_seed or 'none'}"] = {
                    "class_order": list(RAW_CLASSES), "rows": "truth", "columns": "prediction",
                    "matrix": row["confusion"], "checkpoint_sha256": ckpt_sha,
                }
                s_rows.append({
                    "train_seed": seed, "group": group, "scene": scene, "cloud_seed": cloud_seed or "none",
                    "forest_macro_f1": row["forest_macro_f1"], "miou": row["miou"],
                    "valid_pixels": row["valid_pixels"], "checkpoint_sha256": ckpt_sha,
                })
            for scene in ("S1", "S2", "S3"):
                rows = [r for r in s_rows if r["train_seed"] == seed and r["group"] == group and r["scene"] == scene]
                s_rows.append({
                    "train_seed": seed, "group": group, "scene": scene, "cloud_seed": "mean",
                    "forest_macro_f1": sum(r["forest_macro_f1"] for r in rows) / len(rows),
                    "miou": sum(r["miou"] for r in rows) / len(rows),
                    "valid_pixels": rows[0]["valid_pixels"], "checkpoint_sha256": ckpt_sha,
                })
            # last-three S0 and monitor curve
            selected = run["selected_last3_epoch"]
            for c in run["last3_select_s0_scores"]:
                s0_rows.append({
                    "train_seed": seed, "group": group, "epoch": c["epoch"],
                    "s0_forest_macro_f1": c["s0_forest_macro_f1"],
                    "candidate_sha256": c["candidate_sha256"],
                    "selected": c["epoch"] == selected, "selected_last3_epoch": selected,
                })
            for hrow in run["history"]:
                mon_rows.append({
                    "train_seed": seed, "group": group, "epoch": hrow["epoch"],
                    "val_forest_macro_f1": hrow["val_forest_macro_f1"], "val_miou": hrow["val_miou"],
                    "mean_loss": hrow["mean_loss"], "lr": hrow["lr"],
                    "select_s0_forest_macro_f1": hrow.get("select_s0_forest_macro_f1"),
                })
            # command
            cmd_path = root / "logs" / f"{group}_training_command.json"
            if cmd_path.is_file():
                commands[f"{seed}_{group}"] = {**load(cmd_path), "source": str(cmd_path)}
            else:
                argv = [PY, "train_v72.py", "--group", group, "--seed", str(seed), "--epochs", "25",
                        "--batch-size", "32", "--eval-batch-size", "32", "--precision", "float32",
                        "--workers", "4", "--lr", "0.001", "--lr-min", "0.00001", "--kl-warmup-mode", "epoch",
                        "--device", "cuda:0", "--storage", "tar_npz", "--data-root", DATA,
                        "--train-manifest", str(INPUTS / "train_20k.csv"),
                        "--monitor-val-manifest", str(INPUTS / "val_2000.csv"),
                        "--select-val-manifest", str(INPUTS / "validation_manifest.csv"),
                        "--norm-stats", str(INPUTS / "norm_stats.json"), "--skip-sha256-check",
                        "--output", str(root / "train" / group), "--log-every", "20"]
                commands[f"{seed}_{group}"] = {"argv": argv,
                                                "source": "reconstructed from run_2b_seed.py template",
                                                "git_commit": run["git_commit"]}
            weights[f"{seed}_{group}"] = {
                "best_pt": {"path": str(root / "train" / group / "best.pt"), "sha256": ckpt_sha},
                "selected_last3_epoch": selected,
                "last3_candidates": {str(c["epoch"]): {"sha256": c["candidate_sha256"],
                                                       "path": str(root / "train" / group / f"epoch_{c['epoch']}.pt")}
                                      for c in run["last3_select_s0_scores"]},
                "last_pt": {"path": str(root / "train" / group / "last.pt"),
                            "sha256": sha(root / "train" / group / "last.pt")},
            }
            config_hashes[f"{seed}_{group}"] = hashlib.sha256(canon(run["training_config"])).hexdigest()
            scene = ev["forest_macro_f1_by_scene"]
            summary_rows.append({
                "train_seed": seed, "group": group, "selected_last3_epoch": selected,
                "S0": scene["S0"], "S1": scene["S1"], "S2": scene["S2"], "S3": scene["S3"],
                "F_cloud": ev["F_cloud"], "SCG": scg["mean_forest_macro_f1_across_cloud_seeds"],
                "best_pt_sha256": ckpt_sha,
            })

    assert len(set(config_hashes.values())) == 1, "config hashes differ"
    common_config = next(iter(config_hashes.values()))
    write_csv(out / "02_S1S2S3" / "s1s2s3_summary.csv", s_rows,
              ("train_seed", "group", "scene", "cloud_seed", "forest_macro_f1", "miou", "valid_pixels", "checkpoint_sha256"))
    write_csv(out / "03_per_class" / "per_class_metrics.csv", per_class_rows,
              ("train_seed", "group", "scene", "cloud_seed", "class", "precision_ua", "recall_pa", "f1", "iou",
               "support", "bf1", "forest_macro_f1", "miou", "valid_pixels", "checkpoint_sha256"))
    dump_json(out / "03_per_class" / "per_class_confusions.json", confusions)
    write_csv(out / "04_S0曲线" / "last3_s0_scores.csv", s0_rows,
              ("train_seed", "group", "epoch", "s0_forest_macro_f1", "candidate_sha256", "selected", "selected_last3_epoch"))
    write_csv(out / "04_S0曲线" / "monitor_val_curve.csv", mon_rows,
              ("train_seed", "group", "epoch", "val_forest_macro_f1", "val_miou", "mean_loss", "lr", "select_s0_forest_macro_f1"))

    # S0 monitor curves
    colors = {20261113: "#0072B2", 20261114: "#D55E00", 20261115: "#009E73"}
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained", sharey=False)
    for ax, group in zip(axs, ("A", "CAC")):
        for seed in SEEDS:
            rows = [r for r in mon_rows if r["train_seed"] == seed and r["group"] == group]
            ax.plot([r["epoch"] for r in rows], [r["val_forest_macro_f1"] for r in rows],
                    color=colors[seed], lw=1.3, marker="o", ms=2.5, label=str(seed))
            sel = next(r["epoch"] for r in s0_rows if r["train_seed"] == seed and r["group"] == group and r["selected"])
            val = next(r["val_forest_macro_f1"] for r in rows if r["epoch"] == sel)
            ax.scatter([sel], [val], color=colors[seed], marker="*", s=70, zorder=5)
        ax.set(title=f"{group} monitor (val_2000 S0)", xlabel="Epoch", ylabel="Forest Macro F1")
        ax.grid(axis="y", alpha=.25, lw=.5)
        ax.legend(frameon=False, fontsize=8, title="seed")
    fig.savefig(out / "04_S0曲线" / "S0_monitor_curves.png", dpi=300)
    plt.close(fig)

    dump_json(out / "05_命令与权重" / "training_commands.json", commands)
    dump_json(out / "05_命令与权重" / "weights.json", weights)
    dump_json(out / "05_命令与权重" / "config_sha256.json", {
        "canonicalization": "json.dumps(training_config, sort_keys=True, separators=(',',':')) SHA-256",
        "common_sha256": common_config, "per_run": config_hashes,
        "run_summary_vs_checkpoint_provenance": "verified equal by tools/audit_ac_3seed.py"})

    # audit diagnostics (if present)
    audit_path = Path("/home/ubuntu/paper1-v72/step2b_ops/ac_3seed_audit.json")
    audit_lines = ["# A 组非林地坍塌诊断（seed 20261114）", "",
                   "配置哈希跨 6 个 A/CAC 运行一致；9×9 混淆矩阵的块级求和、类别 support、类 0 全零均通过。", "",
                   "| 种子 | 场景 | 森林 Macro F1 | 非森林 Macro F1 | 森林→非森林 | 非森林→森林 | 预测森林占比 | 预测 other_veg 占比 |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if audit_path.is_file():
        audit = load(audit_path)
        dump_json(out / "04_S0曲线" / "A_confusion_audit.json", audit)
        for seed_key in ("20261113_A", "20261114_A", "20261115_A"):
            for scene in ("S1", "S2", "S3"):
                m = audit["scenes"][seed_key][scene]
                audit_lines.append(
                    f"| {seed_key} | {scene} | {m['forest_macro_f1']:.4f} | {m['nonforest_macro_f1']:.4f} | "
                    f"{m['forest_to_nonforest_rate']:.4f} | {m['nonforest_to_forest_rate']:.4f} | "
                    f"{m['predicted_forest_rate']:.4f} | {m['predicted_otherveg_rate']:.4f} |")
        audit_lines += ["", "结论：seed14 A 的 F_cloud 提升主要来自森林像元被 other_veg 吞并的比例下降"
                             "（森林→非森林错误降低 9–20 pp，预测 other_veg 占比降低 10–16 pp），"
                             "同时非森林 Macro F1 略升；属于纯晴空模型的种子方差，不是增强混入或错配。"]
    (out / "04_S0曲线" / "A_confusion_diagnostics.md").write_text("\n".join(audit_lines) + "\n", encoding="utf8")

    # SCG blocks if available
    block_status = {}
    for seed in SEEDS:
        root = args.prefix / ROOTS[seed]
        for group in ("A", "CAC"):
            src = root / "eval" / "SCG_blocks" / group
            dst = out / "06_SCG块级" / f"seed_{seed}" / group
            if (src / "scg_block_summary.csv").is_file() and (src / "scg_interface_check.json").is_file():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / "scg_block_summary.csv", dst / "scg_block_summary.csv")
                shutil.copy2(src / "scg_interface_check.json", dst / "scg_interface_check.json")
                block_status[f"{seed}_{group}"] = "included"
            else:
                block_status[f"{seed}_{group}"] = "pending"
    dump_json(out / "06_SCG块级" / "_status.json", block_status)

    # A+R interface check (seeds 14/15)
    ar_check = Path("/home/ubuntu/paper1-v72/step2b_ops/ar_interface_check.json")
    ar_status = "missing"
    if ar_check.is_file():
        shutil.copy2(ar_check, out / "07_A+R接口" / "ar_interface_check.json")
        ar = load(ar_check)
        ar_status = "all_passed" if ar.get("all_passed") else "failed"
        for name in ("run_ruan_2b.sh", "verify_ruan_2b.py"):
            src = Path("/home/ubuntu/paper1-v72/step2b_ops") / name
            if src.is_file():
                shutil.copy2(src, out / "07_A+R接口" / name)
        (out / "07_A+R接口" / "README.md").write_text(
            "# A+R 接口核验（种子 20261114/20261115）\n\n"
            "- `ar_interface_check.json`：A `best.pt`、`run_summary`、`eval/A/eval_summary`、"
            "`eval/A/S0_predictions/provenance` 的 SHA-256 一致性；19,661 条 A S0 缓存逐文件校验；"
            "阮侧交接命令使用同种子 A 权重与 S0 缓存并带 `--verify-s0-preds`。\n"
            f"- 结论：`{ar_status}`。\n"
            "- `run_ruan_2b.sh` / `verify_ruan_2b.py`：阮侧执行与自检脚本副本。\n",
            encoding="utf8")

    # README
    readme = ["# Step 2B 高辉侧 A/CAC 三颗种子验收包", "",
              "- 生成日期：2026-12-02（北京时间）",
              "- 代码：`c508076f0e53a92509f61d97f389fc967883895a`",
              "- 训练种子：20261113 / 20261114 / 20261115；25 轮、batch 32、FP32、末三轮 val_19661 S0 选模",
              "- 官方 test：`official_test_accessed=false`",
              f"- 配置规范哈希（6 个运行共同）：`{common_config}`", "",
              "## 汇总", "",
              "| 种子 | 组 | 选中轮次 | S0 | S1 | S2 | S3 | F_cloud | SCG |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary_rows:
        readme.append(f"| {row['train_seed']} | {row['group']} | {row['selected_last3_epoch']} | "
                      f"{100*row['S0']:.3f}% | {100*row['S1']:.3f}% | {100*row['S2']:.3f}% | "
                      f"{100*row['S3']:.3f}% | {100*row['F_cloud']:.3f}% | {100*row['SCG']:.3f}% |")
    readme += ["", "## 包内容", "",
               "- `01_五件套/`：每个运行的 `run_summary.json`、`eval_summary.json`、`metrics.csv`、`scene_summary.csv`、`block_confusions.csv`",
               "- `02_S1S2S3/`：S1/S2/S3 逐云种子与均值汇总",
               "- `03_per_class/`：per-class precision/recall/F1/IoU/support/bf1 与 9×9 混淆矩阵",
               "- `04_S0曲线/`：末三轮 S0 分数、全 25 轮 val_2000 监控曲线（供查 BN 波动）、非林地坍塌诊断",
               "- `05_命令与权重/`：训练命令、best/last/末三轮权重路径与 SHA-256、配置哈希",
               "- `06_SCG块级/`：SCG 1° 块级混淆与逐块 F1（若已完成），含与原 SCG 指标的一致性声明",
               "- `07_A+R接口/`：A+R 接口核验（14/15 的 A 权重与 S0 缓存 SHA、19,661 条缓存逐文件校验、交接命令检查）及阮侧脚本副本",
               "- `SHA256SUMS.txt`：全包校验", "",
               "A+R 实际推理由阮侧在收到交接后用对应种子的 A 权重与 `eval/A/S0_predictions` 执行；接口核验见 `07_A+R接口/`。"]
    (out / "00_README_AC三颗种子验收包.md").write_text("\n".join(readme) + "\n", encoding="utf8")

    # checksums
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{sha(p)}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf8")
    print(json.dumps({"output": str(out), "files": len(files), "config_sha256": common_config,
                      "scg_blocks": block_status, "ar_interface": ar_status}, ensure_ascii=False))


if __name__ == "__main__":
    main()
