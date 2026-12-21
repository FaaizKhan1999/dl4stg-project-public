"""Frozen evaluation splits for the Multan Road pilot (see docs/notes/eval-protocol.md).

Everything here is deterministic given the data and a seed. scripts/make_splits.py writes
the results to data/splits/pilot/; scoring (src/evaluate.py) reads those frozen files.

Models must get their inputs ONLY through `model_inputs()`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src import dataset as DS
from src.data.load import REPO_ROOT, TZ

SPLIT_DIR = DS.SPLIT_DIR   # data/splits/pilot unless DL4STG_DATASET says otherwise
GAP_RUNS_PATH = REPO_ROOT / "data" / "interim" / "pilot" / "gap_lengths.parquet"

Period = Literal["train", "val", "test", "val2", "train_tune"]
Task = Literal["A", "B", "C"]

BIN = pd.Timedelta(minutes=15)
SLOTS_PER_DAY = 52  # 06:00 .. 18:45
LONG_BLOCK_MIN = 75
HIDE_FRACTION = 0.10
HIDE_MAX_FRACTION = 0.12  # a block that would push an approach above this is redrawn
SEEDS = (0, 1, 2)
WINDOW = 8
HORIZONS = (1, 2, 4)
NEIGHBOUR_MIN_SHARE = 0.05

# Approaches that start mid-period: inputs only, never targets (fixed list, not recomputed).
LATE_STARTERS = ("4712-SN", "6725-WE", "6727-SN", "6814-SN", "6808-NS")
# The "real new camera" case for Task B: held out in every fold, scored separately.
NEW_CAMERA = "6808-NS"
# Sites held out together (about 270 m apart).
JOINT_SITES = ((4712, 4713),)

# Columns that are never model inputs (leakage).
FORBIDDEN_COUNT_COLS = (
    "expected_count", "eligible_target", "suspect_low", "low_volume", "uncertain",
    "coverage_min", "lane_lost_min", "approach_lost_min", "approach_silent_min", "missing_lanes",
    "core_lane_reads", "all_lane_reads", "valid_vehicles", "invalid_reads",
    "reason",  # not on the allowed list; `quiet` would reveal near-zero counts
)
FORBIDDEN_APPROACH_COLS = (
    "mean_count_observed", "observed_share", "eligible_target",
    "evening_to_afternoon_ratio",  # computed from counts over all 60 days, incl. test
)
ALLOWED_COUNT_COLS = ("approach_id", "bin", "count", "observed", "dark", "low_light",
                      "positions_in_service", "camera_set")


# ------------------------------------------------------------------ periods
def periods() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Half-open [start, end) ranges in PKT, whole days. Another dataset (src.dataset) has its own
    main periods, defined by day numbers (bins are its local wall-clock times, labelled PKT)."""
    t = lambda s: pd.Timestamp(s, tz=TZ)  # noqa: E731
    if DS.PERIOD_DAYS is not None:
        p = DS.PERIOD_DAYS
        day = lambda n: pd.Timestamp(p["start"], tz=TZ) + pd.Timedelta(days=n - 1)  # noqa: E731
        return {k: (day(v[0]), day(v[1] + 1)) for k, v in p.items() if k != "start"}
    return {
        "train": (t("2026-09-06"), t("2026-10-11")),  # 6 Sep – 10 Oct (final fits)
        "val": (t("2026-10-11"), t("2026-10-18")),    # 11 – 17 Oct (val1)
        "test": (t("2026-10-18"), t("2026-11-05")),   # 18 Oct – 4 Nov
        # second validation window, inside train; when tuning, models fit on train_tune
        "val2": (t("2026-10-04"), t("2026-10-11")),   # 4 – 10 Oct
        "train_tune": (t("2026-09-06"), t("2026-10-04")),  # 6 Sep – 3 Oct
        # analysis views (chunk 10), never used by the main evaluation:
        # learning curve: the LAST n days of train (final fits) and of train_tune (epoch choice)
        "train_last14": (t("2026-09-27"), t("2026-10-11")),
        "train_last21": (t("2026-09-20"), t("2026-10-11")),
        "train_last28": (t("2026-09-13"), t("2026-10-11")),
        "tune_last14": (t("2026-09-20"), t("2026-10-04")),
        "tune_last21": (t("2026-09-13"), t("2026-10-04")),
        # rolling origin, window 2: fit 6 – 26 Sep, epoch choice on 27 Sep – 3 Oct, test = val2;
        # (window 1: fit = train_tune, epoch choice on val2, test = val)
        "train_roll2": (t("2026-09-06"), t("2026-09-27")),
        "val_roll2": (t("2026-09-27"), t("2026-10-04")),
    }


# The three disjoint periods covering all 60 days; val2 / train_tune are tuning views of train.
MAIN_PERIODS = ("train", "val", "test")
VAL_WINDOWS = ("val", "val2")


def in_period(bins: pd.Series, period: Period) -> pd.Series:
    lo, hi = periods()[period]
    return (bins >= lo) & (bins < hi)


def _slot(bins: pd.Series) -> pd.Series:
    return ((bins.dt.hour - 6) * 4 + bins.dt.minute // 15).astype(int)


# ------------------------------------------------------------------ targets
def target_approaches(data: dict) -> list[str]:
    """eligible_target approaches minus the late starters (fixed list)."""
    a = data["approaches"]
    elig = a.loc[a["eligible_target"].astype(bool), "approach_id"]
    return sorted(x for x in elig if x not in LATE_STARTERS)


def scorable(counts: pd.DataFrame, approaches, appendix: bool = False) -> pd.Series:
    """Scored-bin rule. Main: observed, target, not low_light, not dark. Appendix: observed, target."""
    m = counts["observed"].astype(bool) & counts["approach_id"].isin(list(approaches))
    if not appendix:
        m &= ~counts["low_light"].astype(bool) & ~counts["dark"].astype(bool)
    return m


# ------------------------------------------------------------------ folds
@dataclass(frozen=True)
class Fold:
    fold: int
    sites: tuple[int, ...]
    held_out: tuple[str, ...]  # every approach at the held-out site(s), plus NEW_CAMERA
    scored: tuple[str, ...]    # held-out target approaches

    def to_dict(self) -> dict:
        return {"fold": self.fold, "site_ids": list(self.sites),
                "held_out_approaches": list(self.held_out), "scored_approaches": list(self.scored)}


def site_folds(data: dict) -> list[Fold]:
    """One fold per site with a target approach; JOINT_SITES are held out together."""
    a = data["approaches"]
    targets = set(target_approaches(data))
    site_of = a.set_index("approach_id")["site_id"].astype(int)
    target_sites = sorted({int(site_of[x]) for x in targets})
    groups: list[tuple[int, ...]] = []
    used: set[int] = set()
    for s in target_sites:
        if s in used:
            continue
        g = next((j for j in JOINT_SITES if s in j), (s,))
        groups.append(tuple(sorted(g)))
        used |= set(g)
    folds = []
    for i, g in enumerate(groups):
        appr = sorted(site_of.index[site_of.isin(g)])
        held = sorted(set(appr) | {NEW_CAMERA})
        folds.append(Fold(i, tuple(int(x) for x in g), tuple(held),
                          tuple(x for x in appr if x in targets)))
    return folds


# ------------------------------------------------------------------ Task A masks
def _outage_run_lengths() -> np.ndarray:
    if GAP_RUNS_PATH.exists():
        runs = pd.read_parquet(GAP_RUNS_PATH)
    else:  # regenerate (same code that wrote it)
        from src.data.load import load_pilot
        from src.viz.eda import _counts, _eligible, missing_runs
        d = load_pilot()
        runs = missing_runs(_counts(d), _eligible(d))
    return np.sort(runs.loc[runs["reason_group"] == "missing: outage", "n_bins"].to_numpy())


def gap_masks(data: dict, period: Period, seed: int) -> pd.DataFrame:
    """Hidden bins for Task A.

    For each target approach, blocks are placed until about HIDE_FRACTION of its main-scorable
    bins in `period` are hidden. A block is a window of consecutive bins within one day whose
    length (in bins) is drawn from the outage runs in gap_lengths.parquet (one run per draw).
    A window may contain bins that are already missing (they stay missing), but never an
    observed dark or low_light bin, so nothing visible sits inside a hidden block. Windows
    do not overlap or touch earlier blocks. If no window of the drawn length fits anywhere,
    the longest free segment of a random day is used instead (block_len_min records the
    actual window).

    Returns columns: approach_id, bin, block_id, block_len_min, is_long.
    """
    lengths = _outage_run_lengths()
    c = data["counts_15min"]
    c = c[in_period(c["bin"], period) & c["approach_id"].isin(target_approaches(data))].copy()
    c["date"] = c["bin"].dt.tz_localize(None).dt.normalize()
    c["slot"] = _slot(c["bin"])
    c["score"] = scorable(c, c["approach_id"].unique())
    c["blocker"] = c["observed"].astype(bool) & ~c["score"]  # observed dark / low_light

    rows = []
    block_id = 0
    for k, aid in enumerate(sorted(c["approach_id"].unique())):
        rng = np.random.default_rng([seed, k])
        g = c[c["approach_id"] == aid]
        dates = np.array(sorted(g["date"].unique()))
        score = np.zeros((len(dates), SLOTS_PER_DAY), bool)
        free = np.ones((len(dates), SLOTS_PER_DAY), bool)
        di = np.searchsorted(dates, g["date"].to_numpy())
        score[di, g["slot"]] = g["score"].to_numpy()
        free[di, g["slot"]] = ~g["blocker"].to_numpy()
        n_target = HIDE_FRACTION * score.sum()
        hidden = 0
        attempts = 0
        while hidden < n_target and attempts < 5000:
            attempts += 1
            L = int(rng.choice(lengths))
            # all start positions where the whole window is free
            cs = np.concatenate([np.zeros((len(dates), 1), int), np.cumsum(free, axis=1)], axis=1)
            ok = (cs[:, L:] - cs[:, :-L] == L) if L <= SLOTS_PER_DAY else np.zeros((len(dates), 0), bool)
            cand = np.argwhere(ok)
            if len(cand):
                day, start = cand[rng.integers(len(cand))]
            else:  # longest free segment of a random day
                day = int(rng.integers(len(dates)))
                best, cur, s0 = (0, 0), 0, 0
                for j in range(SLOTS_PER_DAY + 1):
                    if j < SLOTS_PER_DAY and free[day, j]:
                        cur += 1
                    else:
                        if cur > best[1]:
                            best = (j - cur, cur)
                        cur = 0
                start, L = best
                if L == 0:
                    continue
            new = score[day, start:start + L].sum()
            if new == 0 or hidden + new > HIDE_MAX_FRACTION * score.sum():
                continue
            slots = np.flatnonzero(score[day, start:start + L]) + start
            for s in slots:
                rows.append((aid, dates[day], int(s), block_id, L * 15))
            hidden += new
            free[day, max(0, start - 1):start + L + 1] = False  # no overlap, no touching
            block_id += 1
    m = pd.DataFrame(rows, columns=["approach_id", "date", "slot", "block_id", "block_len_min"])
    m["bin"] = (pd.to_datetime(m["date"]) + pd.Timedelta(hours=6) + m["slot"] * BIN).dt.tz_localize(TZ)
    m["is_long"] = m["block_len_min"] >= LONG_BLOCK_MIN
    return m[["approach_id", "bin", "block_id", "block_len_min", "is_long"]].sort_values(
        ["approach_id", "bin"]).reset_index(drop=True)


# ------------------------------------------------------------------ Task C origins
def forecast_origins(data: dict, period: Period, window: int = WINDOW,
                     horizons: tuple[int, ...] = HORIZONS) -> pd.DataFrame:
    """Forecast cases: (approach_id, origin_bin, horizon, target_bin, main).

    origin_bin is the LAST bin of the input window (inputs: origin-window+1 .. origin).
    Window and target are in the same day. Rows cover every observed target-approach bin
    in `period` (appendix set); `main` marks bins that satisfy the main scored-bin rule.
    """
    c = data["counts_15min"]
    targets = target_approaches(data)
    c = c[in_period(c["bin"], period) & scorable(c, targets, appendix=True)]
    main = scorable(c, targets)
    slot = _slot(c["bin"])
    out = []
    for h in horizons:
        ok = slot - h - (window - 1) >= 0  # window starts at or after 06:00 of the same day
        out.append(pd.DataFrame({
            "approach_id": c.loc[ok, "approach_id"].to_numpy(),
            "origin_bin": (c.loc[ok, "bin"] - h * BIN).to_numpy(),
            "horizon": h,
            "target_bin": c.loc[ok, "bin"].to_numpy(),
            "main": main[ok].to_numpy(),
        }))
    return pd.concat(out, ignore_index=True).sort_values(
        ["horizon", "approach_id", "target_bin"]).reset_index(drop=True)


# ------------------------------------------------------------------ training-period graph
def train_movements(data: dict, exclude: tuple[str, ...] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """movements and travel_times recomputed from the training period only.

    Rows touching an approach in `exclude` (held-out site in Task B) are dropped before
    shares are computed. median_travel_s is the vehicle-weighted median of the per-bin
    medians (the exact median is not recoverable from travel_times).
    """
    tt = data["travel_times_15min"]
    tt = tt[in_period(tt["bin"], "train")]
    if exclude:
        tt = tt[~tt["from_approach"].isin(exclude) & ~tt["to_approach"].isin(exclude)]
    tt = tt.reset_index(drop=True)
    if tt.empty:   # a dataset without movements (external validation)
        return data["movements"].iloc[:0].copy(), tt

    def wmedian(g):
        g = g.sort_values("median_s")
        cw = g["vehicles"].cumsum()
        return float(g["median_s"].iloc[int(np.searchsorted(cw, cw.iloc[-1] / 2))])

    keys = ["from_approach", "to_approach"]
    mv = tt.groupby(keys)["vehicles"].sum().reset_index()
    med = tt.groupby(keys)[["median_s", "vehicles"]].apply(wmedian).rename("median_travel_s")
    mv = mv.join(med, on=keys)
    mv["share_of_from"] = mv["vehicles"] / mv.groupby("from_approach")["vehicles"].transform("sum")
    return mv, tt


def neighbours(data: dict, min_share: float = NEIGHBOUR_MIN_SHARE) -> dict[str, list[str]]:
    """approach -> approaches linked by a training-period movement with share_of_from >= min_share
    in either direction."""
    mv, _ = train_movements(data)
    mv = mv[mv["share_of_from"] >= min_share]
    nb: dict[str, set[str]] = {a: set() for a in data["approaches"]["approach_id"]}
    for f, t in zip(mv["from_approach"], mv["to_approach"]):
        if f != t:
            nb[f].add(t)
            nb[t].add(f)
    return {k: sorted(v) for k, v in sorted(nb.items())}


# ------------------------------------------------------------------ model inputs
def model_inputs(data: dict, task: Task, fold: int | Fold | None = None,
                 mask: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """The ONLY way models get inputs.

    - counts: whitelisted columns of counts_15min (+ calendar features, camera_set_change);
      forbidden columns never appear.
      Task A: bins in `mask` -> count NaN, observed False.
      Task B: every approach of the held-out fold (incl. NEW_CAMERA) -> NaN / False, all periods.
      Task C: unchanged; models must only use bins up to each origin.
    - approaches: static metadata without derived statistics.
    - road_segments: unchanged. movements / travel_times: training period only
      (Task B: without the held-out approaches).
    counts_by_type_15min is not provided (it would reveal hidden counts).
    """
    c = data["counts_15min"]
    c = c[list(ALLOWED_COUNT_COLS)].copy()
    c["observed"] = c["observed"].astype(bool)
    exclude: tuple[str, ...] = ()
    if task == "A":
        if mask is None:
            raise ValueError("Task A needs a gap mask")
        hide = c.set_index(["approach_id", "bin"]).index.isin(
            pd.MultiIndex.from_frame(mask[["approach_id", "bin"]]))
    elif task == "B":
        if fold is None:
            raise ValueError("Task B needs a fold")
        f = fold if isinstance(fold, Fold) else site_folds(data)[fold]
        exclude = f.held_out
        hide = c["approach_id"].isin(exclude).to_numpy()
    elif task == "C":
        hide = np.zeros(len(c), bool)
    else:
        raise ValueError(task)
    c.loc[hide, "count"] = np.nan
    c.loc[hide, "observed"] = False
    if task == "B":  # nothing about the held-out site's cameras either
        c.loc[hide, "positions_in_service"] = np.nan
        c.loc[hide, "camera_set"] = None

    c = c.sort_values(["approach_id", "bin"]).reset_index(drop=True)
    c["date"] = c["bin"].dt.tz_localize(None).dt.normalize()
    c["slot"] = _slot(c["bin"])
    c["dow"] = c["bin"].dt.day_of_week
    c["is_sunday"] = c["dow"] == 6
    prev = c.groupby("approach_id")["camera_set"].shift()
    c["camera_set_change"] = prev.notna() & (c["camera_set"] != prev)

    a = data["approaches"].drop(columns=[x for x in FORBIDDEN_APPROACH_COLS
                                         if x in data["approaches"]])
    mv, tt = train_movements(data, exclude)
    out = {"counts": c, "approaches": a, "road_segments": data["road_segments"],
           "movements": mv, "travel_times": tt}
    for k in ("adjacency", "adjacency_paths"):   # fixed sensor graphs (external validation; static)
        if k in data:
            out[k] = data[k]
    return out


# ------------------------------------------------------------------ Task C guard
@dataclass
class ForecastBatch:
    """All forecast cases of a period, built only from bins <= each origin.

    origins     DataFrame (approach_id, origin_bin, horizon, target_bin, main), N rows
    x, m        (N, W) counts / observed mask of the case's approach, window ending at origin
    x_all, m_all (N, A, W) the same window for every approach (order: approach_ids)
    lag1d, lag1d_obs, lag7d, lag7d_obs   (N,) the target bin 1 / 7 days earlier (all before origin)
    cal         DataFrame (N rows) of target-bin calendar/light: slot, dow, is_sunday, dark, low_light
    y           (N,) target counts, only when include_target=True (for fitting on train/val)
    Per unique origin bin (every approach; for same-day context and graph models):
    ob_bins     (B,) the distinct origin bins; ob_of (N,) index of each case's origin bin
    day_x, day_m (B, A, 52) counts / observed of the origin's day, 06:00 .. origin; bins after
                the origin are NaN / False (never read)
    lag_x, lag_m (B, A, H, 2) each horizon's target bin 1 and 7 days earlier (NaN / False if the
                target bin is not in the origin's day or before the data)
    Iterating yields one dict per origin.
    """
    origins: pd.DataFrame
    approach_ids: list[str]
    x: np.ndarray
    m: np.ndarray
    x_all: np.ndarray
    m_all: np.ndarray
    lag1d: np.ndarray
    lag1d_obs: np.ndarray
    lag7d: np.ndarray
    lag7d_obs: np.ndarray
    cal: pd.DataFrame
    y: np.ndarray | None = None
    ob_bins: pd.DatetimeIndex | None = None
    ob_of: np.ndarray | None = None
    day_x: np.ndarray | None = None
    day_m: np.ndarray | None = None
    lag_x: np.ndarray | None = None
    lag_m: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.origins)

    def __iter__(self):
        for i in range(len(self)):
            yield {"origin": self.origins.iloc[i], "x": self.x[i], "m": self.m[i],
                   "x_all": self.x_all[i], "m_all": self.m_all[i],
                   "lag1d": self.lag1d[i], "lag1d_obs": self.lag1d_obs[i],
                   "lag7d": self.lag7d[i], "lag7d_obs": self.lag7d_obs[i],
                   "cal": self.cal.iloc[i], "y": None if self.y is None else self.y[i]}


def forecast_batches(data: dict, period: Period, window: int = WINDOW,
                     horizons: tuple[int, ...] = HORIZONS, include_target: bool = False,
                     origins: pd.DataFrame | None = None) -> ForecastBatch:
    """The only input Task C models may use. Counts come from model_inputs(data, "C") and every
    array is sliced so that no bin after the origin is read (the target only if include_target)."""
    o = forecast_origins(data, period, window, horizons) if origins is None else origins
    o = o.reset_index(drop=True)
    c = model_inputs(data, "C")["counts"]
    ids = sorted(c["approach_id"].unique())
    X = c.pivot(index="approach_id", columns="bin", values="count").reindex(ids)
    M = c.pivot(index="approach_id", columns="bin", values="observed").reindex(ids).fillna(False)
    bins = X.columns
    X, M = X.to_numpy(float), M.to_numpy(bool)
    X = np.where(M, X, np.nan)
    if DS.NAME != "pilot":   # external validation: float32 windows (counts are integers, exact); the pilot unchanged
        X = X.astype(np.float32)
    ai = np.searchsorted(ids, o["approach_id"].to_numpy())
    oi = bins.get_indexer(o["origin_bin"])
    ti = bins.get_indexer(o["target_bin"])
    if (oi < 0).any() or (ti < 0).any():
        raise ValueError("origin or target bin outside the data")
    cols = oi[:, None] + np.arange(-window + 1, 1)[None, :]  # <= origin only
    x_all = X[:, cols].transpose(1, 0, 2)
    m_all = M[:, cols].transpose(1, 0, 2)
    x = x_all[np.arange(len(o)), ai]
    m = m_all[np.arange(len(o)), ai]

    def lag(n):
        li = ti - n * SLOTS_PER_DAY
        ok = li >= 0
        v = np.full(len(o), np.nan)
        ob = np.zeros(len(o), bool)
        v[ok] = X[ai[ok], li[ok]]
        ob[ok] = M[ai[ok], li[ok]]
        assert (li[ok] < oi[ok]).all()
        return np.where(ob, v, np.nan), ob

    l1, l1o = lag(1)
    l7, l7o = lag(7)
    cc = c.set_index(["approach_id", "bin"])
    key = pd.MultiIndex.from_arrays([o["approach_id"], o["target_bin"]])
    cal = cc.loc[key, ["slot", "dow", "is_sunday", "dark", "low_light"]].reset_index(drop=True)
    y = None
    if include_target:
        y = np.where(M[ai, ti], X[ai, ti], np.nan)

    # per distinct origin bin, every approach (bins are whole days of 52, so col % 52 = slot)
    ob, ob_of = np.unique(oi, return_inverse=True)
    slot = ob % SLOTS_PER_DAY
    s52 = np.arange(SLOTS_PER_DAY)[None, :]
    upto = s52 <= slot[:, None]                                   # 06:00 .. origin
    dcols = np.where(upto, (ob - slot)[:, None] + s52, ob[:, None])  # after the origin: not read
    assert (dcols <= ob[:, None]).all()
    day_x = np.where(upto[:, None, :], X[:, dcols].transpose(1, 0, 2), np.nan)
    day_m = upto[:, None, :] & M[:, dcols].transpose(1, 0, 2)
    H = len(horizons)
    lag_x = np.full((len(ob), len(ids), H, 2), np.nan)
    lag_m = np.zeros((len(ob), len(ids), H, 2), bool)
    for k, h in enumerate(horizons):
        same_day = slot + h < SLOTS_PER_DAY
        for j, back in enumerate((1, 7)):
            li = ob + h - back * SLOTS_PER_DAY
            ok = same_day & (li >= 0)
            assert (li[ok] < ob[ok]).all()
            lag_m[ok, :, k, j] = M[:, li[ok]].T
            lag_x[ok, :, k, j] = np.where(M[:, li[ok]], X[:, li[ok]], np.nan).T
    return ForecastBatch(o, ids, x, m, x_all, m_all, l1, l1o, l7, l7o, cal, y,
                         pd.DatetimeIndex(bins[ob]), ob_of, day_x, day_m, lag_x, lag_m)


# ------------------------------------------------------------------ frozen files
def load_targets() -> list[str]:
    return json.loads((SPLIT_DIR / "targets.json").read_text())["targets"]


def load_folds() -> list[Fold]:
    j = json.loads((SPLIT_DIR / "folds.json").read_text())
    return [Fold(f["fold"], tuple(f["site_ids"]), tuple(f["held_out_approaches"]),
                 tuple(f["scored_approaches"])) for f in j["folds"]]


def load_gap_masks(split: Period, seed: int) -> pd.DataFrame:
    return pd.read_parquet(SPLIT_DIR / f"gap_masks_{split}_seed{seed}.parquet")


def load_forecast_origins(split: Period) -> pd.DataFrame:
    return pd.read_parquet(SPLIT_DIR / f"forecast_origins_{split}.parquet")


def load_neighbours() -> dict[str, list[str]]:
    return json.loads((SPLIT_DIR / "neighbours.json").read_text())


def split_path(name: str) -> Path:
    return SPLIT_DIR / name
