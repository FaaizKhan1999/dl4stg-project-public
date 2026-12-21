"""Problem figures (corridor-day GIFs, space-time, dusk, outages together, vehicle mix).

    python scripts/viz_problem.py [--only corridor_day space_time dusk outages_together vehicle_mix]

Output: results/figures/problem/. Aggregated 15-min counts only.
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
from src.viz.problem import FIGS  # noqa: E402

OUT = REPO_ROOT / "results" / "figures" / "problem"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(FIGS))
    ap.add_argument("--single-column", action="store_true",
                    help="write 3.5 in wide versions (text >= 7 pt) to results/figures/report/")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_pilot()
    if args.single_column:
        from src.viz.report_figs import PROBLEM
        for name, f in PROBLEM.items():
            print(f"{name} (1 col): {f(d)}")
        return
    for name in args.only or FIGS:
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = FIGS[name](d, OUT)
        print(f"{name}: {time.time() - t:.1f}s {json.dumps(r, default=str)}")


if __name__ == "__main__":
    main()
