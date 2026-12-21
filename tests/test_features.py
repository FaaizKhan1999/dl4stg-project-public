"""Tests of the feature builder (src/data/features.py)."""
import copy

import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.data.features import build_features, denormalise, normalise
from src.data.load import PILOT_DIR, load_pilot

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")

FORBIDDEN = {"expected_count", "mean_count_observed", "observed_share", "eligible_target",
             "suspect_low", "low_volume", "uncertain", "coverage_min", "lane_lost_min",
             "approach_lost_min", "approach_silent_min", "missing_lanes", "core_lane_reads",
             "all_lane_reads", "valid_vehicles", "invalid_reads", "reason",
             "evening_to_afternoon_ratio", "count", "observed"}


@pytest.fixture(scope="module")
def d():
    return load_pilot()


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_no_forbidden_columns(d, task):
    kw = {"A": {"mask": S.load_gap_masks("test", 0)}, "B": {"fold": 2}, "C": {}}[task]
    F = build_features(S.model_inputs(d, task, **kw))
    assert not FORBIDDEN & set(F.table.columns)
    assert len(F.table) == 22 * 60 * 52


def test_profiles_use_training_period_only(d):
    F0 = build_features(S.model_inputs(d, "C"))
    d2 = copy.copy(d)
    c = d["counts_15min"].copy()
    after = ~S.in_period(c["bin"], "train")
    c.loc[after, "count"] = c.loc[after, "count"] * 3 + 100
    d2["counts_15min"] = c
    F1 = build_features(S.model_inputs(d2, "C"))
    pd.testing.assert_series_equal(F0.profile, F1.profile)
    pd.testing.assert_series_equal(F0.median, F1.median)
    np.testing.assert_array_equal(F0.table["ha"].to_numpy(), F1.table["ha"].to_numpy())


def test_held_out_site_has_no_profile(d):
    f = S.load_folds()[2]  # 4803
    F = build_features(S.model_inputs(d, "B", fold=f))
    for a in f.held_out:
        assert np.isnan(F.scale([a])).all()
        assert F.profile.loc[a].isna().all()
    other = F.profile.drop(list(f.held_out), level=0)
    assert other.loc[S.load_targets()[0]].notna().all()


def test_light_agrees_with_dark_flag(d):
    F = build_features(S.model_inputs(d, "C"))
    assert F.dark_disagreement < 0.05
    t = F.table
    # minutes_to_sunset decreases by 15 within a day
    one = t.loc["4803-NS"].iloc[:52]
    assert np.allclose(np.diff(one["minutes_to_sunset"]), -15)


def test_normalise_roundtrip(d):
    F = build_features(S.model_inputs(d, "C"))
    ids = np.array(["4803-NS", "6810-WE"])
    x = np.array([100.0, 2000.0])
    assert np.allclose(denormalise(normalise(x, ids, F), ids, F), x)
