"""The dataset switch (chunk 12): which dataset the splits, features, scoring and runs refer to.

    DL4STG_DATASET=pilot    (default) the Multan Road pilot; every path and period as before
    DL4STG_DATASET=pems08   the PEMS08 external-validation subset (src/data/external.py)

Read once at import from the environment, so a process works on ONE dataset. For pems08 every
output goes under results/external/pems08/ and data/splits/pems08/, so nothing of the pilot's
frozen results (results/runs, results/tables, data/splits/pilot) can be read or overwritten by
mistake.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NAME = os.environ.get("DL4STG_DATASET", "pilot")
if NAME not in ("pilot", "pems08"):
    raise ValueError(f"unknown DL4STG_DATASET {NAME!r} (pilot | pems08)")

# (start day, number of days) of the main periods, as calendar dates of the dataset
PERIOD_DAYS = {
    "pilot": None,      # src.splits.periods() keeps the pilot's own table
    # PEMS08 starts 1 Jul 2016; days 1-35 train (29-35 = val2), 36-42 val1, 43-62 test
    "pems08": {"start": "2016-07-01",
               "train": (1, 35), "train_tune": (1, 28), "val2": (29, 35), "val": (36, 42), "test": (43, 62)},
}[NAME]

SPLIT_DIR = REPO_ROOT / "data" / "splits" / NAME
if NAME == "pilot":
    RUNS_DIR = REPO_ROOT / "results" / "runs"
    TABLES_DIR = REPO_ROOT / "results" / "tables"
else:
    RUNS_DIR = REPO_ROOT / "results" / "external" / NAME / "runs"
    TABLES_DIR = REPO_ROOT / "results" / "external" / NAME / "tables"
LEADERBOARD = TABLES_DIR / "leaderboard.csv"

# sun position for the light features: (lat, lon, local time zone of the wall-clock bins)
SUN = {"pilot": (31.52, 74.36, "Asia/Karachi"),
       "pems08": (34.10, -117.30, "America/Los_Angeles")}[NAME]   # PeMS District 8, San Bernardino


def load() -> dict:
    """The dataset's tables, in the pilot loader's schema."""
    if NAME == "pilot":
        from src.data.load import load_pilot
        return load_pilot()
    from src.data.external import load_pems08
    return load_pems08()
