#!/usr/bin/env bash
# v8.1 gate 2: R-CAC*13 smoke test.
#   stage1: 200 optimizer steps, batch_size=4, --rand-cloud-v81
#   stage2: 10 optimizer steps, init=stage1 best.pt, anchor=A13/best.pt
# Writes smoke/RCACstar13_smoke/smoke_summary.json.
set -uo pipefail

PY=/opt/dlami/nvme/paper1-v72-step1/chong-paper1/bin/python
W=/home/ubuntu/paper1-v72/step3_160k_gaohui
IN=/home/ubuntu/paper1-v72/step2a_seed20261113/inputs
DATA=/opt/dlami/nvme/p1-v73-160k-baselines/data_npz
SM=$W/smoke/RCACstar13_smoke
mkdir -p "$SM"
rm -rf "$SM/stage1" "$SM/stage2" "$SM/stage1.log" "$SM/stage2.log" "$SM/smoke_summary.json"

echo "[$(date -u +%FT%TZ)] stage1: 200 steps batch=4 rand-cloud-v81"
"$PY" "$W/repo/train_v72.py" \
  --group CAC --seed 20261113 --output "$SM/stage1" \
  --device cuda:0 --precision float32 --base-channels 16 \
  --train-manifest "$IN/train_parent.csv" \
  --val-manifest "$IN/val_2000.csv" \
  --norm-stats "$IN/norm_stats.json" \
  --data-root "$DATA" --storage tar_npz --scale-mode reflectance --skip-sha256-check \
  --epochs 1 --batch-size 4 --eval-batch-size 4 --workers 4 \
  --lr 0.001 --lr-min 1e-5 --lr-warmup-epochs 1.0 --weight-decay 0.0 --grad-clip-norm 10.0 \
  --kl-warmup-epochs 2.0 --kl-warmup-mode epoch \
  --clean-bn --cloud-ce-weight 0.2 --kl-weight 1.0 \
  --rand-cloud-v81 --cov-min 0.10 --cov-max 0.70 --alpha-min 0.35 --alpha-max 0.85 \
  --max-steps 200 --log-every 20 > "$SM/stage1.log" 2>&1
STAGE1_RC=$?

STAGE2_RC=1
if [ "$STAGE1_RC" -eq 0 ] && [ -f "$SM/stage1/best.pt" ]; then
  echo "[$(date -u +%FT%TZ)] stage2: 10 steps init=stage1/best.pt anchor=A13/best.pt"
  "$PY" "$W/scripts/train_anchored_160k.py" \
    --init-ckpt "$SM/stage1/best.pt" \
    --anchor-ckpt "$W/train/A13/best.pt" \
    --output "$SM/stage2" \
    --seed 20261113 --epochs 1 --lr 5e-5 --lr-min 1e-5 \
    --alpha 0.1 --lam 1.0 --gamma 0.5 --mu 0.0 \
    --rand-cloud-v81 --cov-min 0.10 --cov-max 0.70 --alpha-min 0.35 --alpha-max 0.85 \
    --batch-size 4 --workers 4 --device cuda:0 --log-every 1 --max-steps 10 \
    > "$SM/stage2.log" 2>&1
  STAGE2_RC=$?
else
  echo "[$(date -u +%FT%TZ)] stage1 failed or best.pt missing; skipping stage2" | tee -a "$SM/stage1.log"
fi

"$PY" - "$SM" "$STAGE1_RC" "$STAGE2_RC" <<'PY'
import hashlib, json, math, os, re, sys
from datetime import datetime, timezone
SM = sys.argv[1]; rc1 = int(sys.argv[2]); rc2 = int(sys.argv[3])

def read_jsonl(path, key):
    vals, steps = [], []
    if not os.path.isfile(path):
        return vals, steps
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                d = json.loads(s)
            except Exception:
                continue
            if key in d:
                try:
                    vals.append(float(d[key])); steps.append(int(d.get("step", 0)))
                except Exception:
                    pass
    return vals, steps

def finite_all(vals):
    return len(vals) > 0 and all(math.isfinite(v) for v in vals)

def sha(p):
    if not os.path.isfile(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

s1_loss, s1_steps = read_jsonl(os.path.join(SM, "stage1.log"), "loss")
s2_loss, s2_steps = read_jsonl(os.path.join(SM, "stage2.log"), "total")
stage1_best = os.path.join(SM, "stage1", "best.pt")
stage1_sha = sha(stage1_best)
stage2_summary_path = os.path.join(SM, "stage2", "ft_summary.json")
stage2 = {}
if os.path.isfile(stage2_summary_path):
    stage2 = json.load(open(stage2_summary_path, encoding="utf-8"))
prov = stage2.get("provenance", {}) if isinstance(stage2, dict) else {}
peak = stage2.get("peak_vram_allocated_mb")

log_text = ""
for p in (os.path.join(SM, "stage1.log"), os.path.join(SM, "stage2.log")):
    if os.path.isfile(p):
        log_text += open(p, encoding="utf-8", errors="ignore").read()

checks = {
    "stage1_rc_0": rc1 == 0,
    "stage2_rc_0": rc2 == 0,
    "stage1_steps_ge_200": bool(s1_steps) and max(s1_steps) >= 200,
    "stage2_steps_eq_10": bool(s2_steps) and max(s2_steps) == 10,
    "stage1_losses_finite": finite_all(s1_loss),
    "stage2_losses_finite": finite_all(s2_loss),
    "no_nan_inf_in_logs": re.search(r"\b(nan|inf)\b", log_text, re.IGNORECASE) is None,
    "stage2_anchor_is_A13_best": str(prov.get("anchor_ckpt_sha256", "")).startswith("85b61bb9"),
    "stage2_init_is_stage1_best": bool(stage1_sha) and prov.get("init_ckpt_sha256") == stage1_sha,
    "peak_vram_recorded": isinstance(peak, (int, float)) and float(peak) > 0,
    "peak_vram_lt_4096_mb": isinstance(peak, (int, float)) and float(peak) < 4096.0,
}
passed = all(bool(v) for v in checks.values())
out = {
    "protocol": "step3_160k_v81_rcac13_smoke_gate",
    "split": "train", "official_test_accessed": False,
    "stage1": {"rc": rc1, "steps": (max(s1_steps) if s1_steps else 0),
               "loss_min": (min(s1_loss) if s1_loss else None),
               "loss_max": (max(s1_loss) if s1_loss else None),
               "n_loss_records": len(s1_loss), "best_pt_sha256": stage1_sha},
    "stage2": {"rc": rc2, "steps": (max(s2_steps) if s2_steps else 0),
               "loss_min": (min(s2_loss) if s2_loss else None),
               "loss_max": (max(s2_loss) if s2_loss else None),
               "n_loss_records": len(s2_loss),
               "anchor_ckpt": prov.get("anchor_ckpt"),
               "anchor_ckpt_sha256": prov.get("anchor_ckpt_sha256"),
               "init_ckpt_sha256": prov.get("init_ckpt_sha256"),
               "peak_vram_allocated_mb": peak},
    "checks": checks, "passed": passed,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
json.dump(out, open(os.path.join(SM, "smoke_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
sys.exit(0 if passed else 2)
PY
RC=$?
echo "[$(date -u +%FT%TZ)] smoke summary rc=$RC"
exit "$RC"
