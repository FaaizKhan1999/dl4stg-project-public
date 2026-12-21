"""Rebuild results/tables/leaderboard.csv from results/runs/*/metrics.json.

    python scripts/rebuild_leaderboard.py [--check]

Keeps the latest run per (model, task, split); older runs get a SUPERSEDED marker file.
--check exits non-zero if any row has a dirty/unknown commit or a commit missing from git.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import check_leaderboard, rebuild_leaderboard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    lb = rebuild_leaderboard()
    print(f"{len(lb)} rows, commits: {sorted(set(lb['git_commit']))}")
    if args.check:
        problems = check_leaderboard(lb)
        print("check:", "OK" if not problems else problems)
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
