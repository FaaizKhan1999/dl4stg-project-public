"""Load the Multan Road pilot dataset (data/pilot/final/) with consistent dtypes.

Column meanings are specified in data/pilot/final/README.md.

    from src.data.load import load_pilot, wide_counts
    d = load_pilot()
    X, M = wide_counts(d["counts_15min"])   # approach x bin values and observed mask
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "data" / "pilot" / "final"
TZ = "Asia/Karachi"

TABLES = (
    "approaches",
    "counts_15min",
    "counts_by_type_15min",
    "movements",
    "road_segments",
    "travel_times_15min",
    "vehicle_types",
)

BOOL_COLS = {
    "approaches": ["heading_verified", "road_match_needs_review", "eligible_target"],
    "counts_15min": ["observed", "eligible_target", "uncertain", "suspect_low",
                     "low_volume", "low_light", "dark"],
}


def _resolve(root: str | Path) -> Path:
    root = Path(root)
    return root if root.is_absolute() else REPO_ROOT / root


def _localize(s: pd.Series) -> pd.Series:
    """Bins are stored as naive PKT wall-clock times; make them tz-aware."""
    s = pd.to_datetime(s)
    return s.dt.tz_localize(TZ) if s.dt.tz is None else s.dt.tz_convert(TZ)


def load_pilot(root: str | Path = "data/pilot/final") -> dict[str, pd.DataFrame]:
    """Return {table name: DataFrame} for every Parquet file of the pilot.

    - `bin` is tz-aware (Asia/Karachi).
    - flag columns are numpy bool.
    - counts_15min.count is float64 and NaN wherever `observed` is False.
    """
    root = _resolve(root)
    out: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        df = pd.read_parquet(root / f"{name}.parquet")
        if "bin" in df.columns:
            df["bin"] = _localize(df["bin"])
        for col in BOOL_COLS.get(name, []):
            df[col] = df[col].astype(bool)
        out[name] = df

    c = out["counts_15min"]
    c["count"] = c["count"].astype("float64").where(c["observed"])
    c["approach_id"] = c["approach_id"].astype(str)
    return out


def wide_counts(counts: pd.DataFrame, value: str = "count") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot counts_15min to (approach x bin) matrices.

    Returns (X, M): X holds `value` (NaN where unobserved), M is the boolean
    observed mask with the same index and columns.
    """
    X = counts.pivot(index="approach_id", columns="bin", values=value).sort_index()
    M = counts.pivot(index="approach_id", columns="bin", values="observed")
    M = M.reindex_like(X).fillna(False).astype(bool)
    return X, M


def approach_site(approach_id: pd.Series) -> pd.Series:
    """'4803-NS' -> 4803."""
    return approach_id.str.split("-").str[0].astype(int)


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))
