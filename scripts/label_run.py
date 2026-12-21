"""Relabel saved runs so that a newer run of the same name does not supersede them.

    python scripts/label_run.py LABEL RUN [RUN ...]

Sets "label": LABEL in each run's config.json (results/runs/<run>/; nothing else changes). The
leaderboard then lists the run as <name>@LABEL instead of <name>@<loss>, and
find_run("<name>@LABEL") finds it; find_run("<name>") and find_run("<name>@<loss>") skip it.
Used in chunk 8c to keep the in-sample correction runs (model_C_tcn_corr@insample, ...) next to
the cross-fitted reruns. Run rebuild_leaderboard afterwards (done here).
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import find_run, rebuild_leaderboard  # noqa: E402


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    label, runs = sys.argv[1], sys.argv[2:]
    for r in runs:
        p = find_run(r) / "config.json"
        cfg = json.loads(p.read_text())
        cfg["label"] = label
        p.write_text(json.dumps(cfg, indent=2, default=str))
        print(f"{p.parent.name}: label {label}")
    rebuild_leaderboard()


if __name__ == "__main__":
    main()
