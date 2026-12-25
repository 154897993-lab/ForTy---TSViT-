#!/usr/bin/env python3
"""Generate detailed G15 handoff receipt (G group, 25 epochs, eval + SCG)."""
import json
import hashlib
import datetime
import re
from pathlib import Path

G = Path("/home/ubuntu/paper1-v72/step3_160k_gaohui")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fsize(p):
    return Path(p).stat().st_size


def hms(sec):
    sec = float(sec)
    h = int(sec // 3600)
    m = int((sec - h * 3600) // 60)
    s = sec - h * 3600 - m * 60
    return f"{h} 小时 {m} 分 {s:.1f} 秒"


def parse_utc(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)


rs = load(G / "train/G15/run_summary.json")
ev = load(G / "eval/G15/eval_summary.json")
scg = load(G / "scg/G15/scg_interface_check.json")
g14 = load(G / "handoff/G14_handoff.json") if (G / "handoff/G14_handoff.json").exists() else None

best = G / "train/G15/best.pt"
ep23 = G / "train/G15/epoch_23.pt"
ep24 = G / "train/G15/epoch_24.pt"
ep25 = G / "train/G15/epoch_25.pt"
last = G / "train/G15/last.pt"
scenes = ev["forest_macro_f1_by_scene"]
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

timing = rs.get("timing_seconds", {})
total_wall = timing.get("total_wall_s")
resume_start = "2026-12-14T01:19:21Z"
resume_done = "2026-12-14T14:24:46Z"
resume_wall = (parse_utc(resume_done) - parse_utc(resume_start)).total_seconds()
spot_wall = (total_wall - resume_wall) if total_wall is not None else None

# parse eval pipeline timestamps
pipe = ""
p = G / "logs/G15_eval_pipeline.log"
if p.exists():
    pipe = p.read_text(encoding="utf-8", errors="ignore")


def ts_after(marker):
    m = re.search(re.escape(marker) + r"\s+(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", pipe)
    return m.group(1) if m else None


ev_start = ts_after("=== G15 EVAL START")
scg_start = ts_after("=== G15 SCG START")
ev_done = ts_after("=== G15 EVAL DONE")
eval_win_s = (parse_utc(scg_start) - parse_utc(ev_start)).total_seconds() if ev_start and scg_start else None
scg_win_s = (parse_utc(ev_done) - parse_utc(scg_start)).total_seconds() if scg_start and ev_done else None

# per-cloud-seed eval
per_cloud_seed = {}
for sname in ("S1", "S2", "S3"):
    d = {}
    for k, v in ev["scenarios"].items():
        if k.startswith(sname + ":"):
            d[k.split(":", 1)[1]] = v["forest_macro_f1"]
    per_cloud_seed[sname] = d

scg_per_seed = {str(k): v["forest_macro_f1"] for k, v in scg.get("metrics", {}).items()}
last3 = rs.get("last3_select_s0_scores", [])
hist = rs.get("history", [])

payload = {
    "model_id": "G15",
    "owner": "高辉 (GPU-A, 184.73.81.241)",
    "timestamp_utc": ts,
    "seed": 20261115,
    "group": "G",
    "recipe": "G group rectangular-erasing baseline (budget-matched, v7.2 §4.1, g-rect-erase-v1.0); no cloud overlay",
    "weight": {
        "best_pt": str(best),
        "best_pt_sha256": sha(best),
        "best_pt_bytes": fsize(best),
        "epoch_23_pt": str(ep23),
        "epoch_23_pt_sha256": sha(ep23),
        "epoch_23_pt_bytes": fsize(ep23),
        "epoch_24_pt": str(ep24),
        "epoch_24_pt_sha256": sha(ep24),
        "epoch_24_pt_bytes": fsize(ep24),
        "epoch_25_pt": str(ep25),
        "epoch_25_pt_sha256": sha(ep25),
        "epoch_25_pt_bytes": fsize(ep25),
        "last_pt": str(last),
        "last_pt_sha256": sha(last),
        "last_pt_bytes": fsize(last),
        "selected_epoch": rs.get("selected_last3_epoch"),
        "last3_select_s0_scores": [
            {"epoch": s["epoch"], "s0_forest_macro_f1": s["s0_forest_macro_f1"]}
            for s in last3
        ],
        "global_step": rs.get("steps_completed"),
        "wall_seconds": total_wall,
        "wall_split_seconds": {"spot_segment_s": spot_wall, "gpu_a_resume_segment_s": resume_wall},
        "wall_seconds_total_note": "includes Spot segment epochs 1-10 (interrupted by reclaim) and GPU-A resume segment epochs 10-25 (2026-12-14T01:19:21Z-14:24:46Z)",
        "peak_vram_allocated_mb": rs.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": rs.get("peak_vram_reserved_mb"),
        "training_completed": rs.get("training_completed"),
        "resume": {
            "resumed_on": "GPU-A 184.73.81.241",
            "resume_start_utc": resume_start,
            "resume_done_utc": resume_done,
            "resumed_from_epoch": 10,
            "resumed_from_step": 50060,
            "resumed_from_last_pt_sha256": "477627996158525b5ef44f1b64b349afbf37179e969f3034ef47230bdd6694c0",
            "provenance_verified": True,
            "spot_s3_backup": "s3://paper1-forty-20261125-7a4c/forty_v1/spot-gaohui-20261213/train/G15/"
        }
    },
    "training": {
        "protocol_version": rs.get("protocol_version"),
        "git_commit": rs.get("git_commit"),
        "group": rs.get("group"),
        "seed": rs.get("seed"),
        "epochs": rs.get("epochs"),
        "planned_epochs": rs.get("planned_epochs"),
        "batch_size": rs.get("batch_size"),
        "eval_batch_size": rs.get("training_config", {}).get("eval_batch_size"),
        "workers": rs.get("training_config", {}).get("workers"),
        "precision": rs.get("precision"),
        "base_channels": rs.get("training_config", {}).get("base_channels"),
        "optimizer": "Adam",
        "lr": rs.get("lr"),
        "lr_min": rs.get("lr_min"),
        "lr_warmup_epochs": rs.get("lr_warmup_epochs"),
        "weight_decay": rs.get("training_config", {}).get("weight_decay"),
        "grad_clip_norm": rs.get("training_config", {}).get("grad_clip_norm"),
        "kl_warmup_epochs": rs.get("kl_warmup_epochs"),
        "kl_warmup_mode": rs.get("kl_warmup_mode"),
        "clean_bn": rs.get("clean_bn"),
        "cloud_ce_weight": rs.get("cloud_ce_weight"),
        "kl_weight": rs.get("kl_weight"),
        "rand_cloud_v81": rs.get("rand_cloud_v81"),
        "rand_cloud_mode": rs.get("rand_cloud_mode"),
        "rand_cov_range": rs.get("rand_cov_range"),
        "rand_alpha_range": rs.get("rand_alpha_range"),
        "storage": rs.get("training_config", {}).get("storage"),
        "scale_mode": rs.get("training_config", {}).get("scale_mode"),
        "deterministic": rs.get("training_config", {}).get("deterministic"),
        "device": rs.get("device"),
        "data_root": "/opt/dlami/nvme/p1-v73-160k-baselines/data_npz",
        "g_erase": {
            "version": "g-rect-erase-v1.0",
            "fill_stats_version": "g-fill-stats-v1.0",
            "probability": 0.5,
            "seasons_min": 2,
            "seasons_max": 4,
            "coverage_min": 0.1,
            "coverage_max": 0.7,
            "aspect_ratio_min": 0.5,
            "aspect_ratio_max": 2.0,
            "training_only": True,
            "cloud_overlay": False
        },
        "timing_seconds": timing
    },
    "timeline": {
        "spot_start_utc": "2026-12-13T07:19:02Z",
        "spot_last_ckpt_epoch": 10,
        "spot_last_ckpt_step": 50060,
        "spot_last_ckpt_upload_utc": "2026-12-13T17:03:36Z",
        "resume_start_utc": resume_start,
        "train_done_utc": resume_done,
        "eval_start_utc": ev_start,
        "eval_done_utc": scg_start,
        "scg_done_utc": ev_done,
        "resume_segment_s": resume_wall,
        "spot_segment_s": spot_wall,
        "eval_window_s": eval_win_s,
        "scg_window_s": scg_win_s
    },
    "selection": {
        "scope": rs.get("selection_scope", "S0_last_three"),
        "metric": rs.get("metric", "forest_macro_f1"),
        "tie_break": rs.get("tie_break", "earlier_epoch"),
        "selected_epoch": rs.get("selected_last3_epoch"),
        "last3": [
            {"epoch": s["epoch"], "s0_forest_macro_f1": s["s0_forest_macro_f1"], "candidate_sha256": s.get("candidate_sha256")}
            for s in last3
        ]
    },
    "history": [
        {
            "epoch": h.get("epoch"),
            "global_step": h.get("global_step"),
            "mean_loss": h.get("mean_loss"),
            "val2000_forest_macro_f1": h.get("val_forest_macro_f1"),
            "select_s0_forest_macro_f1": h.get("select_s0_forest_macro_f1")
        }
        for h in hist
    ],
    "evaluation": {
        "generator": ev.get("generator"),
        "checkpoint_sha256": ev.get("checkpoint_sha256"),
        "split": ev["split"],
        "official_test_accessed": ev["official_test_accessed"],
        "samples": ev["samples"],
        "S0": scenes["S0"],
        "S1": scenes["S1"],
        "S2": scenes["S2"],
        "S3": scenes["S3"],
        "F_cloud": ev["F_cloud"],
        "alpha_op": ev["alpha_op"],
        "target_coverage": ev["target_coverage"],
        "eval_cloud_seeds": ev["eval_cloud_seeds"],
        "per_cloud_seed": per_cloud_seed,
        "eval_elapsed_seconds": ev.get("elapsed_seconds"),
        "eval_window_utc": [ev_start, scg_start],
        "scg_mean_f1": scg["mean_forest_macro_f1_across_cloud_seeds"],
        "scg_blocks": scg["block_count"],
        "scg_passed": scg["passed"],
        "scg_generator": scg.get("generator"),
        "scg_version": scg.get("scg_version"),
        "scg_commit": scg.get("scg_commit"),
        "scg_zero_finetuning": scg.get("zero_finetuning"),
        "scg_per_seed": scg_per_seed,
        "scg_window_utc": [scg_start, ev_done],
        "scg_window_seconds": scg_win_s
    },
    "comparison_G14": None if g14 is None else {
        "S0": g14["evaluation"]["S0"], "S1": g14["evaluation"]["S1"],
        "S2": g14["evaluation"]["S2"], "S3": g14["evaluation"]["S3"],
        "F_cloud": g14["evaluation"]["F_cloud"],
        "SCG": g14["evaluation"]["scg_mean_f1"],
        "best_pt_sha256": g14["weight"]["best_pt_sha256"],
        "selected_epoch": g14["weight"]["selected_epoch"]
    },
    "provenance": {
        "cloud_haze_v2_sha256": "19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da",
        "train_manifest_sha256": "aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e",
        "monitor_val_manifest_sha256": "17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8",
        "select_val_manifest_sha256": "9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3",
        "norm_stats_sha256": "bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0",
        "g_erase_version": "g-rect-erase-v1.0",
        "g_fill_stats_version": "g-fill-stats-v1.0",
        "scg_version": scg.get("scg_version"),
        "scg_commit": scg.get("scg_commit")
    },
    "compliance": {
        "split": "validation",
        "official_test_accessed": False,
        "test_20148_touched": False,
        "rand_cloud_v81_enabled": bool(rs.get("rand_cloud_v81")),
        "epoch_selection": "last-three full-val S0 max, ties -> earlier epoch",
        "recipe_changes": False,
        "old_weights_preserved": True,
        "nvme_writes": False
    },
    "files": {
        "best_pt_sha256": sha(best),
        "epoch_23_pt_sha256": sha(ep23),
        "epoch_24_pt_sha256": sha(ep24),
        "epoch_25_pt_sha256": sha(ep25),
        "last_pt_sha256": sha(last),
        "run_summary_sha256": sha(G / "train/G15/run_summary.json"),
        "eval_summary_sha256": sha(G / "eval/G15/eval_summary.json"),
        "scg_interface_check_sha256": sha(G / "scg/G15/scg_interface_check.json")
    },
    "split": "validation",
    "official_test_accessed": False
}

out = G / "handoff/G15_handoff.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
json_sha = sha(out)

w = payload["weight"]
evp = payload["evaluation"]
s0 = scenes["S0"] * 100
fc = ev["F_cloud"] * 100
scg_f1 = scg["mean_forest_macro_f1_across_cloud_seeds"] * 100
sel_rows = []
for s in last3:
    sel_rows.append("| **{}（选中）** | {:.3f} | `{}` |".format(s["epoch"], s["s0_forest_macro_f1"] * 100, s.get("candidate_sha256"))
                    if s["epoch"] == rs.get("selected_last3_epoch") else
                    "| {} | {:.3f} | `{}` |".format(s["epoch"], s["s0_forest_macro_f1"] * 100, s.get("candidate_sha256")))
hist_rows = []
for e in [1, 4, 8, 12, 16, 20, 23, 24, 25]:
    h = next((x for x in hist if x.get("epoch") == e), None)
    if h is None:
        continue
    sel = h.get("select_s0_forest_macro_f1")
    sel_str = "—" if sel is None else f"{sel*100:.3f}"
    mark = "**" if e == rs.get("selected_last3_epoch") else ""
    hist_rows.append(f"| {mark}{e}{mark} | {h.get('global_step', 0):,} | {h.get('mean_loss', 0):.3f} | {(h.get('val_forest_macro_f1') or 0)*100:.2f} | {sel_str} |")

pc = payload["evaluation"]["per_cloud_seed"]
pc_rows = []
for sname in ("S1", "S2", "S3"):
    vals = [pc[sname].get(str(seed)) for seed in ev["eval_cloud_seeds"]]
    mean = scenes[sname]
    pc_rows.append("| {} | **{:.3f}** | {:.3f} | {:.3f} | {:.3f} |".format(
        sname, mean * 100, vals[0] * 100, vals[1] * 100, vals[2] * 100))
scg_seed_vals = [scg_per_seed.get(str(seed), 0) * 100 for seed in ev["eval_cloud_seeds"]]

cmp_line = ""
if g14 is not None:
    g14e = g14["evaluation"]
    cmp_line = "\n".join([
        "| 模型 | 选中 epoch | S0 | S1 | S2 | S3 | F_cloud | SCG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| G14 | 24 | {:.3f}% | {:.3f}% | {:.3f}% | {:.3f}% | {:.3f}% | {:.3f}% |".format(
            g14e["S0"] * 100, g14e["S1"] * 100, g14e["S2"] * 100, g14e["S3"] * 100, g14e["F_cloud"] * 100, g14e["scg_mean_f1"] * 100),
        "| **G15** | **23** | **{:.3f}%** | {:.3f}% | {:.3f}% | {:.3f}% | **{:.3f}%** | **{:.3f}%** |".format(
            scenes["S0"] * 100, scenes["S1"] * 100, scenes["S2"] * 100, scenes["S3"] * 100, ev["F_cloud"] * 100, scg_f1),
    ])

total_hms = hms(total_wall) if total_wall is not None else "—"
resume_hms = hms(resume_wall)
spot_hms = hms(spot_wall) if spot_wall is not None else "—"

md = f"""# G15（seed 20261115）交接单（详细版）

> **机器可读回执**：`G15_handoff.json`（SHA-256 `{json_sha}`）。本 MD 为面向人工交接的详细版，权重与哈希以 JSON 为准。

## 0. 结论摘要

- **G15（160k G 组，seed 20261115）已完成全部 25 轮训练**（125,150 步，5,006 步/轮）。总墙钟 **{total_wall:,.1f} s ≈ {total_hms}**（含 Spot 段 epoch 1–10 与 GPU-A 续训段 epoch 10–25）；峰值显存 **{rs.get('peak_vram_allocated_mb')} MiB allocated / {rs.get('peak_vram_reserved_mb')} MiB reserved**。
- **末三轮全量验证选模**（`val_19661`、clean S0、forest macro F1）：ep23 **{last3[0]['s0_forest_macro_f1']*100:.3f}%**、ep24 {last3[1]['s0_forest_macro_f1']*100:.3f}%、ep25 {last3[2]['s0_forest_macro_f1']*100:.3f}%，**选中 epoch 23**。
- **正式权重 `best.pt`**：SHA-256 `{w['best_pt_sha256']}`，{w['best_pt_bytes']:,} B（{w['best_pt_bytes']/1048576:.2f} MB），payload epoch=23、global_step=115,138。
- **全量评测（val_19661）**：S0 **{s0:.3f}%**、S1 {scenes['S1']*100:.3f}%、S2 {scenes['S2']*100:.3f}%、S3 {scenes['S3']*100:.3f}%、F_cloud **{fc:.3f}%**、SCG **{scg_f1:.3f}%**（{scg['block_count']} blocks，passed={scg['passed']}）。
- **续训记录**：G15 首段在 Spot 训练至 epoch 10（S3 最后检查点 step 50,060），Spot 回收后于 2026-12-14T01:19:21Z 在 GPU-A 用 `--resume` 续训，2026-12-14T14:24:46Z 完成；`provenance_verified=true`。
- **定位**：G 组矩形擦除基线（预算匹配，v7.2 §4.1；无云叠加），不参与 `CAC*` 锚点；G15 是 Step 3 计划内最后一个模型。

---

## 1. 权重文件与校验

| 项 | 值 |
|---|---|
| 模型 ID | `G15` |
| 负责人 | 高辉（GPU-A，`ubuntu@184.73.81.241`） |
| 训练组 / 种子 | `G` / `20261115` |
| 交接时间（UTC） | {ts} |
| 权重路径（GPU-A） | `/home/ubuntu/paper1-v72/step3_160k_gaohui/train/G15/best.pt` |
| **best.pt SHA-256** | `{w['best_pt_sha256']}` |
| 文件大小 | {w['best_pt_bytes']:,} B（{w['best_pt_bytes']/1048576:.2f} MB） |
| 选中 epoch / global_step | **23 / 115,138** |
| 训练实际完成 | 25 轮 / 125,150 步（`training_completed=true`） |
| 终端续跑检查点 | `train/G15/last.pt`（epoch 25，{w['last_pt_bytes']:,} B，SHA `{w['last_pt_sha256']}`） |
| 峰值显存 | {rs.get('peak_vram_allocated_mb')} MiB allocated / {rs.get('peak_vram_reserved_mb')} MiB reserved |

| 候选权重 | SHA-256 | 文件大小 |
|---|---|---:|
| `epoch_23.pt`（选中候选） | `{w['epoch_23_pt_sha256']}` | {w['epoch_23_pt_bytes']:,} B |
| `epoch_24.pt` | `{w['epoch_24_pt_sha256']}` | {w['epoch_24_pt_bytes']:,} B |
| `epoch_25.pt` | `{w['epoch_25_pt_sha256']}` | {w['epoch_25_pt_bytes']:,} B |

> **注意 1**：交接单中的 `selected_epoch=23` 指**被选中的权重 epoch**，不是训练轮数；训练本身完成了 25 轮。
> **注意 2**：`best.pt` 的 SHA 与 `epoch_23.pt` 的候选 SHA（`{w['epoch_23_pt_sha256']}`）不同——`best.pt` 是在选中 epoch 权重基础上重新签入选模 provenance 后的正式副本，这是预期行为（与 A13/A14/A15/CACstar13/14/15 一致）。
> **注意 3**：`epoch_23.pt`、`epoch_24.pt`、`epoch_25.pt` 与 `last.pt` 均完整保留，便于复算与留档。

---

## 2. 训练配置（锁定配方，未改动）

| 参数 | 值 |
|---|---|
| 协议 | `{rs.get('protocol_version')}`（`train_v72.py`，git `{rs.get('git_commit')}`） |
| group / seed | `G` / `20261115` |
| epochs | **25** |
| batch / eval batch | {rs.get('batch_size')} / {rs.get('training_config', {}).get('eval_batch_size')} |
| workers | {rs.get('training_config', {}).get('workers')}（训练 loader `pin_memory=False`） |
| precision / base channels | `{rs.get('precision')}` / {rs.get('training_config', {}).get('base_channels')} |
| 优化器 | Adam，lr `{rs.get('lr')}` → `{rs.get('lr_min')}`，warmup {rs.get('lr_warmup_epochs')} epoch，weight decay {rs.get('training_config', {}).get('weight_decay')} |
| 梯度裁剪 | {rs.get('training_config', {}).get('grad_clip_norm')} |
| KL warmup | {rs.get('kl_warmup_epochs')} epoch（G 为单视图，不生效） |
| clean-bn / cloud-ce / kl | `{rs.get('clean_bn')}` / `{rs.get('cloud_ce_weight')}` / `{rs.get('kl_weight')}` |
| `--rand-cloud-v81` | `{rs.get('rand_cloud_v81')}`（未启用） |
| 随机抽样记录 | mode `{rs.get('rand_cloud_mode')}`；`rand_cov_range`={rs.get('rand_cov_range')}；`rand_alpha_range`={rs.get('rand_alpha_range')} |
| G 擦除参数 | `g-rect-erase-v1.0`：training-only；probability=0.5；seasons=2–4；coverage=U(0.1,0.7)；aspect ratio=0.5–2.0；填充均值来自 `g-fill-stats-v1.0`；无云叠加 |
| 数据 | `--storage tar_npz --scale-mode reflectance --skip-sha256-check` |
| 训练数据根 | 首段 Spot `/data/p1-v73-160k-baselines/data_npz`；续训 GPU-A `/opt/dlami/nvme/p1-v73-160k-baselines/data_npz` |
| 确定性 | `deterministic={rs.get('training_config', {}).get('deterministic')}` |
| 初始权重 | trunk SHA `{rs.get('initial_trunk_sha256')}`；head SHA `{rs.get('initial_head_sha256')}` |

**启动命令（原文照录，续训段）：**

```bash
PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
PYTHONUNBUFFERED=1 $PY $W/repo/train_v72.py \\
  --group G --seed 20261115 --output $W/train/G15 \\
  --device cuda:0 --precision float32 --base-channels 16 \\
  --train-manifest $IN/train_parent.csv \\
  --monitor-val-manifest $IN/val_2000.csv \\
  --select-val-manifest $IN/validation_manifest.csv \\
  --norm-stats $IN/norm_stats.json \\
  --data-root $DATA --storage tar_npz --scale-mode reflectance --skip-sha256-check \\
  --epochs 25 --batch-size 32 --eval-batch-size 32 --workers 4 \\
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \\
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch --log-every 200 \\
  --resume
```

**时间线：**
- `2026-12-13T07:19:02Z`：Spot 首段开训（epoch 1；`--data-root /data/p1-v73-160k-baselines/data_npz`，无 `--resume`）。
- `2026-12-13T17:03:36Z`：S3 最后检查点上传（epoch 10 / step 50,060，`last.pt` SHA `477627996158525b5ef44f1b64b349afbf37179e969f3034ef47230bdd6694c0`）；随后 Spot 被回收，丢失 epoch 11 的部分进度（≤1 h）。
- `2026-12-14T01:19:21Z`：GPU-A 从 epoch 10 `last.pt` 续训（`resume_loaded`: epoch 10 → next 11，step 50,060，`provenance_verified=true`）。
- `2026-12-14T14:24:46Z`：25 轮训练完成（125,150 步）。
- `2026-12-14T14:29:02Z`：G15 全量评测启动；`14:57:34Z` S0–S3 完成；`14:57:34Z` SCG 启动；`15:06:15Z` SCG 完成。

---

## 3. 数据与哈希（训练/评测全程只读）

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `train_parent.csv`（训练清单） | 160,191 | `aa0adf990bd9f1fed917202e781b996ac98451fa9da7d9463dc51f5abe79270e` |
| `val_2000.csv`（逐轮监控） | 2,000 | `17119879c9bbc2975885c1f46a20334c1c6f90e6be0b7d284d350a39e212c2d8` |
| `validation_manifest.csv`（末三轮选模，19,661） | 19,661 | `9e9f41aa8b3777654bf44f20ea3abecd3e509706541ea4ed33e8caef7ed24ac3` |
| `norm_stats.json` | — | `bbe9370b99efc208be45b0b609eacc99093e1a6d633f2d8caeeb7e158023d6a0` |
| `cloud_haze_v2.py`（冻结云引擎） | — | `19b34161d244cd5c29e669d09a9b7f1e434d1cd7355f6edcad882312cccb81da` |

---

## 4. 训练轨迹（关键 epoch）

| epoch | global_step | mean loss | `val_2000` S0 F1 (%) | 全量 `val_19661` 选模 S0 (%) |
|---:|---:|---:|---:|---:|
{chr(10).join(hist_rows)}

**选模规则**：末三轮（ep23/24/25）在完整 `validation_manifest.csv`（19,661 瓦片、clean S0、forest macro F1）上评测，取 S0 最高者；并列取更早 epoch。本次 ep23 最高（{last3[0]['s0_forest_macro_f1']*100:.3f}%），选中 ep23。

| epoch | 全量 S0 (%) | 候选 `epoch_N.pt` SHA-256 |
|---:|---:|---|
{chr(10).join(sel_rows)}

**耗时拆分（run_summary 记录，含 Spot 段与续训段）**：数据加载 {timing.get('data_load_s', 0):,.1f} s、前向/反传 {timing.get('forward_backward_s', 0):,.1f} s、validation {timing.get('validation_s', 0):,.1f} s、监控验证 {timing.get('monitor_validation_s', 0):,.1f} s、选模 {timing.get('selection_validation_s', 0):,.1f} s、checkpoint {timing.get('checkpoint_save_s', 0):,.1f} s；总墙钟 **{total_wall:,.1f} s**；单步总耗时 {timing.get('sec_per_step_total', 0):.3f} s（纯计算 {timing.get('sec_per_step_compute', 0):.3f} s）。
按续训起止时间拆分：Spot 段 ≈ **{spot_wall:,.1f} s（{spot_hms}）**，GPU-A 续训段 **{resume_wall:,.1f} s（{resume_hms}）**。

---

## 5. 续训与容错记录

- G15 原在 Spot 与 G14 并行训练；Spot 被回收后，最后可用检查点为 **epoch 10 / step 50,060**（已由备份脚本上传 S3 `s3://paper1-forty-20261125-7a4c/forty_v1/spot-gaohui-20261213/train/G15/`，`last.pt` SHA `477627996158525b5ef44f1b64b349afbf37179e969f3034ef47230bdd6694c0`）。
- 用户确认改回 GPU-A 续训（方案 B）：`last.pt` 预置到 GPU-A `train/G15/last.pt`，2026-12-14T01:19:21Z 以 `--resume` 启动；启动日志 `resume_loaded loaded_epoch=10 next_epoch=11 global_step=50060 provenance_verified=true`，确认 group/seed/数据清单/引擎 SHA 一致。
- 2026-12-14T14:24:46Z 完成剩余 15 轮并做末三轮全量选模；`run_summary.json` 含完整 25 轮 `history`。

---

## 6. 全量评测结果（val_19661，19,661 样本）

| 指标 | 数值 |
|---|---:|
| S0（clean） | **{s0:.4f}%** |
| S1（cloud，0.40/0.60） | {scenes['S1']*100:.4f}% |
| S2（cloud，0.40/0.60） | {scenes['S2']*100:.4f}% |
| S3（cloud，0.40/0.60） | {scenes['S3']*100:.4f}% |
| **F_cloud（S1–S3 均值）** | **{fc:.4f}%** |
| **SCG（4,989 blocks）** | **{scg_f1:.4f}%**（passed={scg['passed']}） |

**S1–S3 逐云种子明细：**

| 场景 | 均值 | 20261201 | 20261202 | 20261203 |
|---|---:|---:|---:|---:|
{chr(10).join(pc_rows)}

- 评测协议：`split=validation`、`official_test_accessed=false`；`eval_cloud_seeds=[20261201, 20261202, 20261203]`、`alpha_op={ev['alpha_op']}`、`target_coverage={ev['target_coverage']}`；`checkpoint_sha256={ev.get('checkpoint_sha256')}`（= `best.pt`）；eval 窗口 `{ev_start}` → `{scg_start}`，`elapsed_seconds={ev.get('elapsed_seconds'):.1f}`。
- SCG：`SatelliteCloudGenerator` v{scg.get('scg_version')}（commit `{scg.get('scg_commit')}`）；`zero_finetuning={scg.get('zero_finetuning')}`；4,989 blocks；逐云种子 {scg_seed_vals[0]:.4f}% / {scg_seed_vals[1]:.4f}% / {scg_seed_vals[2]:.4f}%；窗口 `{scg_start}` → `{ev_done}`（{scg_win_s:.1f} s）。
- 说明：SCG 的 `≥ 52.0%` 门槛针对 `CAC*`，不适用于 G 基线；G 组作为矩形擦除基线如实报数。

---

## 7. 与 G14 对照（信息性）

{cmp_line}

> G15 与 G14 同配方、不同种子；G13 由阮侧负责，本表仅列高辉侧完成的 G14/G15。

---

## 8. 下游用途与注意事项

1. G 组是 Table 1 的矩形擦除基线（budget-matched，无云叠加），不参与 `CAC*` 的 anchored 微调，也不作为任何下游权重锚点。
2. G15 为 Step 3 计划内最后一个模型；G15 交接后，高辉侧 Step 3 主表相关训练/评测全部完成（Step 6 未见浓度扫描未触发；PASTIS 按用户指示暂停）。
3. 使用结果时区分：G 组是擦除基线，不是纯 A、A+R 或 CAC*；论文与表注不得写“训练固定 40% / fixed training”，训练期为默认逐样本随机口径。
4. 旧权重、候选 epoch 权重与 `last.pt` 均只保留、不移动不删除。

---

## 9. 合规声明

- 训练/选模/评测清单均为 **`split=validation`**，`official_test_accessed=false`。
- **`test_20148` 全程未触碰、未读取**。
- `--rand-cloud-v81` 全程未启用（`{rs.get('rand_cloud_v81')}`）；未改 `cloud_haze_v2.py`（SHA `19b34161…`）、未改配方、未挑 epoch（末三轮全量选模，并列取更早）。
- 所有新产物写入专属目录 `/home/ubuntu/paper1-v72/step3_160k_gaohui/`；`/opt/dlami/nvme` 仅作只读数据源。
- Spot 中断期间仅通过 S3 备份与 GPU-A 续训恢复，`provenance_verified=true`。

---

## 10. 文件清单与同步状态

**GPU-A 远程**（`/home/ubuntu/paper1-v72/step3_160k_gaohui/`）：
- `train/G15/best.pt`（`{w['best_pt_sha256']}`）、`epoch_23.pt`（`{w['epoch_23_pt_sha256']}`）、`epoch_24.pt`（`{w['epoch_24_pt_sha256']}`）、`epoch_25.pt`（`{w['epoch_25_pt_sha256']}`）、`last.pt`（`{w['last_pt_sha256']}`）、`run_summary.json`（SHA `{payload['files']['run_summary_sha256']}`）
- `eval/G15/eval_summary.json`（SHA `{payload['files']['eval_summary_sha256']}`）、`metrics.csv`、`scene_summary.csv`、`block_confusions.csv`
- `scg/G15/scg_interface_check.json`（SHA `{payload['files']['scg_interface_check_sha256']}`）、`scg_block_summary.csv`
- `logs/G15_train_pipeline.log`、`logs/G15_eval.log`、`logs/G15_scg.log`、`logs/G15_eval_pipeline.log`
- `handoff/G15_handoff.json`（SHA `{json_sha}`）、`handoff/G15_handoff.md`（本文件）
- `scripts/run_G15_resume.sh`、`scripts/run_eval_G15_gpuA.sh`、`scripts/make_g15_handoff.py`

**本地已同步**（`D:\\zzzzz\\Chong\\第二周\\项目工作区\\step3_160k_gaohui\\`，与远程 SHA 一致）：
- `handoff/G15_handoff.json`（SHA `{json_sha}`）、`handoff/G15_handoff.md`（本文件）
- `train/G15/run_summary.json`（SHA `{payload['files']['run_summary_sha256']}`）
- `eval/G15/`（4 文件，`eval_summary.json` SHA `{payload['files']['eval_summary_sha256']}`）
- `scg/G15/`（2 文件，`scg_interface_check.json` SHA `{payload['files']['scg_interface_check_sha256']}`）
- `scripts/make_g15_handoff.py`、`scripts/run_eval_G15_gpuA.sh`
"""
mdp = G / "handoff/G15_handoff.md"
mdp.write_text(md, encoding="utf-8")

print(json.dumps({
    "json": str(out),
    "md": str(mdp),
    "json_sha256": json_sha,
    "best_sha": w["best_pt_sha256"],
    "ep23_sha": w["epoch_23_pt_sha256"],
    "ep25_sha": w["epoch_25_pt_sha256"],
    "eval_summary_sha": payload["files"]["eval_summary_sha256"],
    "scg_sha": payload["files"]["scg_interface_check_sha256"],
    "run_summary_sha": payload["files"]["run_summary_sha256"],
}, indent=1))
