"""Run all Phase 1 offline recalculation scripts in order, then build receipt + SHA256SUMS.json."""
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ORDER = [
    "p01_test_val_controls_fig.py",
    "p03_confusion_metrics.py",
    "p08_france_screening.py",
    "p09_table05_intervals_spatial.py",
    "build_receipt.py",
]


def main():
    for name in ORDER:
        path = SCRIPTS_DIR / name
        print(f"=== running {name} ===", flush=True)
        r = subprocess.run([sys.executable, str(path)], cwd=str(SCRIPTS_DIR))
        if r.returncode != 0:
            print(f"FAILED: {name} exit={r.returncode}")
            raise SystemExit(r.returncode)
    print("ALL PHASE 1 SCRIPTS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
