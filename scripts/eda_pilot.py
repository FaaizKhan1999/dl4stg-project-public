"""Exploratory analysis of the Multan Road pilot dataset.

    python scripts/eda_pilot.py                 # all sections
    python scripts/eda_pilot.py --only gaps     # one section

Figures -> results/figures/eda/, tables -> results/tables/eda/,
gap runs -> data/interim/pilot/gap_lengths.parquet. Paths are relative to the repo root.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.load import load_pilot  # noqa: E402
from src.viz.eda import SECTIONS, Out  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=list(SECTIONS), action="append",
                   help="run only this section (repeatable)")
    p.add_argument("--root", default="data/pilot/final", help="pilot data folder (relative to repo root)")
    args = p.parse_args()

    d = load_pilot(args.root)
    out = Out()
    results = {}
    for name in args.only or SECTIONS:
        t0 = time.time()
        print(f"\n=== {name} " + "=" * (60 - len(name)))
        results[name] = SECTIONS[name](d, out)
        print(json.dumps(results[name], indent=2, default=str))
        print(f"({time.time() - t0:.1f}s)")
    return results


if __name__ == "__main__":
    main()
