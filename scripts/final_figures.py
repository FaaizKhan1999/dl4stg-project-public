"""Final-results figures (src/viz/final_figs.py), report style, single column.

    python scripts/final_figures.py [--only ingredients spatial_forest gap_length horizon count_maps error_maps]

Output: results/figures/final/<name>_1col.{pdf,png}. Run scripts/final_models.py and
scripts/summary_tables.py first.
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
from src.viz.final_figs import FIGS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(FIGS))
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    for name in args.only or FIGS:
        t = time.time()
        r = FIGS[name](d)
        print(f"{name}: {time.time() - t:.1f}s {json.dumps(r, default=str)[:600]}")


if __name__ == "__main__":
    main()
