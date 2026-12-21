"""Baseline figures (test period) and the interactive dashboard.

    python scripts/viz_baselines.py [--only gap_examples error_maps leaderboards error_by_hour
                                            forecast_fan task_b_level_vs_shape dashboard]

Reads saved runs from scripts/run_baselines.py. Output: results/figures/baselines/ and
results/figures/dashboard.html.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.load import load_pilot  # noqa: E402
from src.viz.baseline_figs import FIGS, dashboard  # noqa: E402

OUT = REPO_ROOT / "results" / "figures" / "baselines"
ALL = list(FIGS) + ["dashboard"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=ALL)
    ap.add_argument("--single-column", action="store_true",
                    help="write 3.5 in wide versions (text >= 7 pt) to results/figures/report/")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_pilot()
    if args.single_column:
        from src.viz.report_figs import BASELINES
        for name, f in BASELINES.items():
            print(f"{name} (1 col): {f(d)}")
        return
    for name in args.only or ALL:
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = dashboard(d, OUT.parent / "dashboard.html") if name == "dashboard" else FIGS[name](d, OUT)
        print(f"{name}: {time.time() - t:.1f}s {json.dumps(r, default=str)}")


if __name__ == "__main__":
    main()
