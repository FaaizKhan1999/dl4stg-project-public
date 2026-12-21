"""Tests of the frozen splits (src/splits.py, data/splits/pilot/)."""
import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.data.load import PILOT_DIR, load_pilot

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")

EXPECTED_TARGETS = ["3729-EW", "3729-NS", "3729-SN", "3729-WE", "4713-SN", "4713-WE",
                    "4803-NS", "4803-SN", "6725-NS", "6727-EW", "6727-NS", "6808-SN",
                    "6810-EW", "6810-WE", "6814-NS"]

FROZEN_TEST_SHA256 = {
    "gap_masks_test_seed0.parquet": "3a7dcf178633d1e37c949f5b79e8cddbb2ea16cd26422cf99440da623ec9ba8b",
    "gap_masks_test_seed1.parquet": "9d6ac2d413f5fd4e71c13601b74c68ba01bcc0953a629bbf9a1c938e2f078f5a",
    "gap_masks_test_seed2.parquet": "8d3db3fb05178475b9483cc2a7a5d9bdf56bdc13ead8076a87c5f7ec7e318e9a",
    "forecast_origins_test.parquet": "6e5b47cb905d1ce9969590fe2b2b1b6c02114f0bf2a69ea4a0da1a744e9d607a",
}
FORBIDDEN = set(S.FORBIDDEN_COUNT_COLS) | set(S.FORBIDDEN_APPROACH_COLS) | {
    "expected_count", "mean_count_observed", "observed_share", "eligible_target", "suspect_low",
    "low_volume", "uncertain", "coverage_min", "lane_lost_min", "approach_lost_min",
    "approach_silent_min", "missing_lanes", "core_lane_reads", "all_lane_reads",
    "valid_vehicles", "invalid_reads"}


@pytest.fixture(scope="module")
def d():
    return load_pilot()


@pytest.fixture(scope="module")
def counts(d):
    return d["counts_15min"].set_index(["approach_id", "bin"])


def test_periods_disjoint_and_cover_60_days(d):
    p = S.periods()
    assert p["train"][1] == p["val"][0] and p["val"][1] == p["test"][0]
    days = {k: (v[1] - v[0]).days for k, v in p.items()}
    assert {k: days[k] for k in S.MAIN_PERIODS} == {"train": 35, "val": 7, "test": 18}
    b = d["counts_15min"]["bin"]
    member = sum(S.in_period(b, k).astype(int) for k in S.MAIN_PERIODS)
    assert (member == 1).all()
    # val2 = last week of train; train_tune = train without val2
    assert days["val2"] == 7 and p["val2"][1] == p["train"][1]
    assert p["train_tune"] == (p["train"][0], p["val2"][0])
    tt, v2, tr = (S.in_period(b, k) for k in ("train_tune", "val2", "train"))
    assert not (tt & v2).any() and ((tt | v2) == tr).all()


def test_test_split_unchanged():
    """The test masks / origins are frozen: hashes recorded when they were first built."""
    import hashlib
    frozen = {
        "gap_masks_test_seed0.parquet", "gap_masks_test_seed1.parquet",
        "gap_masks_test_seed2.parquet", "forecast_origins_test.parquet"}
    man = __import__("json").loads((S.SPLIT_DIR / "MANIFEST.json").read_text())
    for f in frozen:
        h = hashlib.sha256((S.SPLIT_DIR / f).read_bytes()).hexdigest()
        assert h == FROZEN_TEST_SHA256[f], f
    assert man["periods"]["test"] == [p.isoformat() for p in S.periods()["test"]]


def test_target_set(d):
    assert S.target_approaches(d) == EXPECTED_TARGETS
    assert S.load_targets() == EXPECTED_TARGETS
    assert not set(S.LATE_STARTERS) & set(EXPECTED_TARGETS)


@pytest.mark.parametrize("split", ["val", "val2", "test"])
@pytest.mark.parametrize("seed", S.SEEDS)
def test_gap_masks(d, counts, split, seed):
    m = S.load_gap_masks(split, seed)
    # frozen file == regeneration (reproducible for a seed)
    pd.testing.assert_frame_equal(m, S.gap_masks(d, split, seed), check_dtype=False)
    assert S.in_period(m["bin"], split).all()
    assert m["approach_id"].isin(EXPECTED_TARGETS).all()
    t = counts.loc[pd.MultiIndex.from_frame(m[["approach_id", "bin"]])]
    assert t["observed"].all() and not t["dark"].any() and not t["low_light"].any()
    assert not m.duplicated(["approach_id", "bin"]).any()
    # every block within one day, length consistent
    g = m.groupby("block_id")
    assert (g["bin"].apply(lambda s: s.dt.date.nunique()) == 1).all()
    span = (g["bin"].max() - g["bin"].min()) / pd.Timedelta(minutes=15) + 1
    assert (span * 15 <= g["block_len_min"].first()).all()
    assert (m["is_long"] == (m["block_len_min"] >= 75)).all()
    # about 10% (±3%) of each target's main-scorable bins in the period
    c = d["counts_15min"]
    n = c[S.in_period(c["bin"], split) & S.scorable(c, EXPECTED_TARGETS)].groupby("approach_id").size()
    frac = m.groupby("approach_id").size().reindex(n.index, fill_value=0) / n
    assert frac.between(0.07, 0.13).all(), frac.to_dict()


def test_gap_masks_differ_by_seed():
    a, b = S.load_gap_masks("test", 0), S.load_gap_masks("test", 1)
    assert not a[["approach_id", "bin"]].equals(b[["approach_id", "bin"]])


def test_folds(d):
    folds = S.site_folds(d)
    assert [f.to_dict() for f in folds] == [f.to_dict() for f in S.load_folds()]
    # one fold per site that has a target; 4712 joins 4713 -> 8 folds for this pilot
    assert len(folds) == 8
    sites = [s for f in folds for s in f.sites]
    assert len(sites) == len(set(sites))
    target_sites = {int(x.split("-")[0]) for x in EXPECTED_TARGETS}
    assert target_sites <= set(sites)
    assert any(set(f.sites) == {4712, 4713} for f in folds)
    scored = [a for f in folds for a in f.scored]
    assert sorted(scored) == EXPECTED_TARGETS  # every target scored in exactly one fold
    a = d["approaches"]
    for f in folds:
        at_site = set(a.loc[a["site_id"].isin(f.sites), "approach_id"])
        assert at_site | {S.NEW_CAMERA} == set(f.held_out)


@pytest.mark.parametrize("k", range(8))
def test_model_inputs_hide_held_out_site(d, k):
    f = S.load_folds()[k]
    inp = S.model_inputs(d, "B", fold=f)
    c = inp["counts"]
    h = c[c["approach_id"].isin(f.held_out)]
    assert h["count"].isna().all() and not h["observed"].any()
    assert h["positions_in_service"].isna().all()
    mv, tt = inp["movements"], inp["travel_times"]
    for t in (mv, tt):
        assert not t["from_approach"].isin(f.held_out).any()
        assert not t["to_approach"].isin(f.held_out).any()


def test_model_inputs_task_a_hides_mask(d):
    m = S.load_gap_masks("test", 0)
    c = S.model_inputs(d, "A", mask=m)["counts"].set_index(["approach_id", "bin"])
    h = c.loc[pd.MultiIndex.from_frame(m[["approach_id", "bin"]])]
    assert h["count"].isna().all() and not h["observed"].any()
    # nothing else hidden
    assert c["observed"].sum() == d["counts_15min"]["observed"].sum() - len(m)


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_model_inputs_no_forbidden_columns(d, task):
    kw = {"A": {"mask": S.load_gap_masks("test", 0)}, "B": {"fold": 0}, "C": {}}[task]
    inp = S.model_inputs(d, task, **kw)
    assert not FORBIDDEN & set(inp["counts"].columns)
    assert not FORBIDDEN & set(inp["approaches"].columns)
    assert "counts_by_type_15min" not in inp
    assert S.in_period(inp["travel_times"]["bin"], "train").all()


@pytest.mark.parametrize("split", ["val", "val2", "test"])
def test_forecast_origins(d, split):
    o = S.load_forecast_origins(split)
    pd.testing.assert_frame_equal(o, S.forecast_origins(d, split), check_dtype=False)
    assert set(o["horizon"]) == set(S.HORIZONS)
    assert ((o["target_bin"] - o["origin_bin"]) == o["horizon"] * pd.Timedelta(minutes=15)).all()
    start = o["origin_bin"] - (S.WINDOW - 1) * pd.Timedelta(minutes=15)
    assert (start.dt.date == o["target_bin"].dt.date).all()
    assert (start.dt.hour >= 6).all()
    assert S.in_period(o["target_bin"], split).all()
    c = d["counts_15min"].set_index(["approach_id", "bin"])
    t = c.loc[pd.MultiIndex.from_arrays([o["approach_id"], o["target_bin"]])]
    assert t["observed"].all()
    main = (~t["dark"] & ~t["low_light"]).to_numpy()
    assert (o["main"].to_numpy() == main).all()


def test_neighbours_symmetric(d):
    nb = S.load_neighbours()
    assert nb == S.neighbours(d)
    for a, lst in nb.items():
        for b in lst:
            assert a in nb[b]


def test_forecast_batches_ignore_the_future(d):
    """Changing every count after a cut-off does not change any batch with origin <= cut-off."""
    import copy

    import numpy as np
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    b0 = S.forecast_batches(d, "test", origins=o)
    d2 = copy.copy(d)
    c = d["counts_15min"].copy()
    later = c["bin"] > cut
    c.loc[later & c["observed"], "count"] = c.loc[later & c["observed"], "count"] * 7 + 13
    c.loc[later, "observed"] = ~c.loc[later, "observed"]  # also flip the mask
    d2["counts_15min"] = c
    b1 = S.forecast_batches(d2, "test", origins=o)
    for f in ("x", "m", "x_all", "m_all", "lag1d", "lag1d_obs", "lag7d", "lag7d_obs"):
        np.testing.assert_array_equal(getattr(b0, f), getattr(b1, f), err_msg=f)
    assert b0.y is None
    # and the target itself is excluded from the window
    assert (o["target_bin"] > o["origin_bin"]).all()


def test_forecast_batches_shapes(d):
    b = S.forecast_batches(d, "val", include_target=True)
    n = len(S.load_forecast_origins("val"))
    assert len(b) == n and b.x.shape == (n, S.WINDOW) and b.x_all.shape[1:] == (22, S.WINDOW)
    assert np.isfinite(b.y).all()  # targets are observed bins
    first = next(iter(b))
    assert set(first) >= {"x", "m", "cal", "y"}
