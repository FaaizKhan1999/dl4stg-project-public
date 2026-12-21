"""Sanity checks of the pilot dataset against data/pilot/final/README.md.

Failures are data findings: they are reported and marked xfail, never "fixed" here.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.load import PILOT_DIR, load_pilot

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")


@pytest.fixture(scope="module")
def d():
    return load_pilot()


@pytest.fixture(scope="module")
def obs(d):
    c = d["counts_15min"]
    return c[c["observed"]]


def test_shape_and_uniqueness(d):
    c = d["counts_15min"]
    assert len(c) == 68_640 == 22 * 60 * 52
    assert c["approach_id"].nunique() == 22
    assert c["bin"].dt.date.nunique() == 60
    assert c.groupby(c["bin"].dt.date).size().eq(22 * 52).all()
    assert not c.duplicated(["approach_id", "bin"]).any()


def test_bin_range(d):
    b = d["counts_15min"]["bin"]
    assert str(b.dt.tz) == "Asia/Karachi"
    hm = b.dt.hour * 60 + b.dt.minute
    assert hm.min() == 6 * 60 and hm.max() == 18 * 60 + 45
    assert (b.dt.minute % 15 == 0).all()
    assert b.min().date() == pd.Timestamp("2026-09-06").date()
    assert b.max().date() == pd.Timestamp("2026-11-04").date()


def test_count_nan_iff_unobserved(d):
    c = d["counts_15min"]
    assert (c["count"].isna() == ~c["observed"]).all()
    assert (c.loc[c["observed"], "count"] >= 0).all()


def test_count_is_valid_plus_invalid(obs):
    assert np.allclose(obs["count"], obs["valid_vehicles"] + obs["invalid_reads"])


def test_by_type_sums_to_count(d, obs):
    t = d["counts_by_type_15min"]
    s = t.groupby(["approach_id", "bin"])["count"].sum()
    m = obs.set_index(["approach_id", "bin"])["count"].to_frame("count").join(s.rename("by_type"))
    m["by_type"] = m["by_type"].fillna(0)
    assert np.allclose(m["count"], m["by_type"])
    # and no by-type rows for unobserved bins
    keys = pd.MultiIndex.from_frame(t[["approach_id", "bin"]].drop_duplicates())
    assert keys.isin(m.index).all()


def test_approach_and_segment_references(d):
    a = d["approaches"]
    assert set(d["counts_15min"]["approach_id"]) <= set(a["approach_id"])
    seg = set(d["road_segments"]["seg_id"])
    ids = a["osm_segment_id"].dropna().astype(int)
    assert set(ids) <= seg, f"missing segments: {set(ids) - seg}"


def test_movements_and_travel_times_reference_approaches(d):
    ids = set(d["approaches"]["approach_id"])
    for name in ("movements", "travel_times_15min"):
        t = d[name]
        assert set(t["from_approach"]) | set(t["to_approach"]) <= ids, name
