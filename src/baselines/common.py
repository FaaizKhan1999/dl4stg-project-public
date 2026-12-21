"""Shared pieces for the classical baselines.

Interface (all baselines):
    m = Baseline(**hyper).fit(inputs, features, train_period)
    pred = m.predict(...)        # standard prediction frame (src/evaluate.py)
    m.params()                   # fitted parameters (used by the "fit on train only" test)

    Task A / B: predict(inputs, features, rows, seed=..., fold=...)  rows = (approach_id, bin)
    Task C:     predict(batch, features, horizon_rows=None)          batch = splits.forecast_batches
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import Features

BINS_PER_DAY = 52


def pred_frame(task: str, rows: pd.DataFrame, y_hat, *, fold=None, seed=None,
               horizon=None) -> pd.DataFrame:
    y = np.asarray(y_hat, float)
    if np.isnan(y).any():
        raise ValueError(f"{int(np.isnan(y).sum())} NaN predictions")
    return pd.DataFrame({"task": task, "fold": fold, "seed": seed,
                         "horizon": horizon if np.isscalar(horizon) or horizon is None
                         else np.asarray(horizon),
                         "approach_id": rows["approach_id"].to_numpy(),
                         "bin": rows["bin"].to_numpy(), "y_hat": y})


class Wide:
    """approach x bin matrix of the (masked) input counts; NaN where not observed."""

    def __init__(self, counts: pd.DataFrame):
        self.ids = sorted(counts["approach_id"].unique())
        X = counts.pivot(index="approach_id", columns="bin", values="count").reindex(self.ids)
        M = counts.pivot(index="approach_id", columns="bin", values="observed").reindex(self.ids)
        self.bins = X.columns
        M = M.fillna(False).to_numpy(bool)
        self.X = np.where(M, X.to_numpy(float), np.nan)
        self.n_days = self.X.shape[1] // BINS_PER_DAY
        assert self.X.shape[1] == self.n_days * BINS_PER_DAY

    def idx(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ai = np.searchsorted(self.ids, rows["approach_id"].to_numpy())
        bi = self.bins.get_indexer(pd.to_datetime(rows["bin"]))
        if (bi < 0).any():
            raise ValueError("bin not in inputs")
        return ai, bi

    def days(self) -> np.ndarray:
        """(A, D, 52) view."""
        return self.X.reshape(len(self.ids), self.n_days, BINS_PER_DAY)


def ha_rows(F: Features, rows: pd.DataFrame) -> np.ndarray:
    return F.ha(rows["approach_id"].to_numpy(), rows["bin"])


def site_xy(approaches: pd.DataFrame) -> pd.DataFrame:
    """km coordinates (local equirectangular) and heading unit vector per approach."""
    a = approaches.set_index("approach_id")
    lat0 = 31.5
    out = pd.DataFrame(index=a.index)
    out["x_km"] = (a["lon"].astype(float) - 74.28) * 111.32 * np.cos(np.radians(lat0))
    out["y_km"] = (a["lat"].astype(float) - lat0) * 110.57
    h = np.radians(a["heading_deg"].astype(float))
    out["hs"], out["hc"] = np.sin(h), np.cos(h)
    out["heading_deg"] = a["heading_deg"].astype(float)
    out["road_class"] = a["road_class"]
    out["road_name"] = a["road_name"]
    out["site_id"] = a["site_id"]
    return out


def distance_km(xy: pd.DataFrame) -> pd.DataFrame:
    p = xy[["x_km", "y_km"]].to_numpy()
    d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame(d, index=xy.index, columns=xy.index)


def fallback(y: np.ndarray, *alts: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float).copy()
    for a in alts:
        bad = ~np.isfinite(y)
        if not bad.any():
            break
        y[bad] = np.asarray(a, float)[bad]
    return y


class Baseline:
    name = "baseline"
    task = "?"

    def fit(self, inputs: dict, features: Features, train_period="train"):
        self.F = features
        return self

    def params(self) -> dict:
        return {}
