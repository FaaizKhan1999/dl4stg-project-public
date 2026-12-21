"""Tests of the classical baselines (src/baselines/)."""
import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.baselines import forecasting as FC
from src.baselines import gap_filling as GF
from src.baselines import new_sites as NS
from src.data.features import build_features
from src.data.load import PILOT_DIR, REPO_ROOT, load_pilot
from src.evaluate import prediction_rows

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")

FAST = {"low_rank": {"rank": 2, "iters": 50}, "gp_kriging": {"n_fit_bins": 40},
        "arima_residual": {"orders": [(1, 0)]}}
FORBIDDEN = ["expected_count", "mean_count_observed", "observed_share", "eligible_target",
             "suspect_low", "low_volume", "uncertain", "coverage_min", "lane_lost_min",
             "approach_lost_min", "approach_silent_min", "missing_lanes", "core_lane_reads",
             "all_lane_reads", "valid_vehicles", "invalid_reads", "evening_to_afternoon_ratio",
             "counts_by_type"]


@pytest.fixture(scope="module")
def d():
    return load_pilot()


def _perturbed(d):
    """Copy of the data with every count outside the training period changed."""
    d2 = copy.copy(d)
    c = d["counts_15min"].copy()
    out = ~S.in_period(c["bin"], "train")
    c.loc[out, "count"] = c.loc[out, "count"] * 2 + 50
    d2["counts_15min"] = c
    return d2


def _fit(cls, d, task):
    hp = FAST.get(cls.name, {})
    if task == "A":
        inp = S.model_inputs(d, "A", mask=S.load_gap_masks("val", 0))
        F = build_features(inp)
        return cls(**hp).fit(inp, F), inp, F
    if task == "B":
        inp = S.model_inputs(d, "B", fold=2)
        F = build_features(inp)
        return cls(**hp).fit(inp, F), inp, F
    inp = S.model_inputs(d, "C")
    F = build_features(inp)
    kw = {"approaches": ["4803-NS", "6810-WE"]} if cls is FC.ARIMAResidual else {}
    tb = S.forecast_batches(d, "train", include_target=True)
    return cls(**hp).fit(inp, F, train_batch=tb, **kw), inp, F


ALL = [(c, "A") for c in GF.TASK_A] + [(c, "B") for c in NS.TASK_B] + [(c, "C") for c in FC.TASK_C]


@pytest.mark.parametrize("cls,task", ALL, ids=[f"{t}-{c.name}" for c, t in ALL])
def test_predicts_every_scored_bin(d, cls, task):
    m, inp, F = _fit(cls, d, task)
    if task == "A":
        rows = prediction_rows(d, "A", "val", seed=0)
        p = m.predict(inp, F, rows, seed=0)
    elif task == "B":
        rows = prediction_rows(d, "B", "test", fold=2)
        p = m.predict(inp, F, rows, fold=2)
    else:
        b = S.forecast_batches(d, "val")
        rows = b.origins.rename(columns={"target_bin": "bin"})
        p = m.predict(b, F)
        assert (p["horizon"].to_numpy() == b.origins["horizon"].to_numpy()).all()
    assert len(p) == len(rows)
    assert p["y_hat"].notna().all() and np.isfinite(p["y_hat"]).all()
    assert (p["y_hat"] >= 0).all()
    pd.testing.assert_frame_equal(p[["approach_id", "bin"]].reset_index(drop=True),
                                  rows[["approach_id", "bin"]].reset_index(drop=True),
                                  check_dtype=False)


def test_baseline_code_uses_no_forbidden_column():
    for f in (REPO_ROOT / "src" / "baselines").glob("*.py"):
        text = f.read_text()
        for col in FORBIDDEN:
            assert not re.search(rf"[\"']{col}[\"']", text), f"{f.name} mentions {col}"


@pytest.mark.parametrize("cls,task", ALL, ids=[f"{t}-{c.name}" for c, t in ALL])
def test_fit_uses_training_period_only(d, cls, task):
    m0 = _fit(cls, d, task)[0].params()
    m1 = _fit(cls, _perturbed(d), task)[0].params()
    assert m0.keys() == m1.keys() and m0
    for k in m0:
        np.testing.assert_allclose(np.asarray(m0[k], float), np.asarray(m1[k], float),
                                   rtol=1e-9, atol=1e-9, err_msg=f"{cls.name}: {k}")


def test_task_c_predictions_ignore_the_future(d):
    """A Task C baseline given batches from perturbed-after-cutoff data predicts the same."""
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    m, inp, F = _fit(FC.HADecay, d, "C")
    p0 = m.predict(S.forecast_batches(d, "test", origins=o), F)
    d2 = copy.copy(d)
    c = d["counts_15min"].copy()
    c.loc[c["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = c
    p1 = m.predict(S.forecast_batches(d2, "test", origins=o), F)
    np.testing.assert_array_equal(p0["y_hat"].to_numpy(), p1["y_hat"].to_numpy())


def test_ridge_ar_l1_minimises_scale_weighted_absolute_error():
    """ridge_ar_l1 fits the same model as the ridge AR on absolute error weighted by the approach
    scale (= absolute count error, the WAPE numerator): on its training rows that error is no
    larger than the ridge fit's, and it is deterministic."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    s = rng.uniform(0.5, 20, 400)
    z = X @ np.array([0.5, -0.2, 0.0, 0.3, 0.1]) + rng.standard_t(1.5, 400) * 0.3
    l1, l2 = FC.PooledLADAR(alpha=0.0), FC.PooledRidgeAR(alpha=1e-6)
    m1, m2 = l1._fit_h(X, z, s), l2._fit_h(X, z, s)
    err = lambda m: float(np.sum(s * np.abs(m.predict(X) - z)))  # noqa: E731
    assert err(m1) <= err(m2) + 1e-9
    np.testing.assert_array_equal(m1.coef_, l1._fit_h(X, z, s).coef_)
    # the weights matter: unweighted LAD is worse on the weighted objective
    from sklearn.linear_model import QuantileRegressor
    m0 = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(X, z)
    assert err(m1) <= err(m0) + 1e-9
