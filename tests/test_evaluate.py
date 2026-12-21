"""Tests of the scorer (src/evaluate.py)."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.data.load import PILOT_DIR, load_pilot
from src.evaluate import MissingPredictions, score

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")


@pytest.fixture(scope="module")
def d():
    return load_pilot()


@pytest.fixture(scope="module")
def truth(d):
    return d["counts_15min"].set_index(["approach_id", "bin"])["count"]


def _frame(task, rows, y, fold=None, seed=None, horizon=None):
    return pd.DataFrame({"task": task, "fold": fold, "seed": seed, "horizon": horizon,
                         "approach_id": rows["approach_id"].to_numpy(),
                         "bin": rows["bin"].to_numpy(), "y_hat": y})


def _perfect(d, truth, task, split="test", offset=0.0):
    parts = []
    look = lambda r: truth.reindex(pd.MultiIndex.from_frame(r[["approach_id", "bin"]])).to_numpy()  # noqa
    if task == "A":
        for seed in S.SEEDS:
            m = S.load_gap_masks(split, seed)
            parts.append(_frame("A", m, look(m) + offset, seed=seed))
    elif task == "B":
        c = d["counts_15min"]
        c = c[S.in_period(c["bin"], split) & c["observed"]]
        for f in S.load_folds():
            r = c[c["approach_id"].isin(list(f.scored) + [S.NEW_CAMERA])]
            parts.append(_frame("B", r, look(r) + offset, fold=f.fold))
    else:
        o = S.load_forecast_origins(split).rename(columns={"target_bin": "bin"})
        for h, g in o.groupby("horizon"):
            parts.append(_frame("C", g, look(g) + offset, horizon=int(h)))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_perfect_predictions_score_zero(d, truth, task):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a perfect, complete prediction set raises no warning
        r = score(_perfect(d, truth, task), d, task)
    s = r["summary"]
    assert np.allclose(s[["MAE", "RMSE"]].to_numpy(float), 0)
    assert r["headline"]["MAE"] == 0 and r["headline"]["n_bins"] > 0


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_constant_offset(d, truth, task):
    r = score(_perfect(d, truth, task, offset=5.0), d, task)
    assert np.isclose(r["headline"]["MAE"], 5.0) and np.isclose(r["headline"]["RMSE"], 5.0)


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_missing_prediction_raises(d, truth, task):
    p = _perfect(d, truth, task)
    with pytest.raises(MissingPredictions):
        score(p.iloc[1:], d, task)


def test_extra_predictions_warn(d, truth):
    p = _perfect(d, truth, "A")
    extra = p.iloc[:1].copy()
    extra["bin"] = extra["bin"] - pd.Timedelta(days=30)  # a bin outside the mask
    with pytest.warns(UserWarning, match="not scored"):
        score(pd.concat([p, extra]), d, "A")


def test_main_excludes_dark_and_low_light(d, truth):
    """Task B: wrong predictions on dark / low_light bins change only the appendix."""
    p = _perfect(d, truth, "B")
    c = d["counts_15min"].set_index(["approach_id", "bin"])
    flag = c.loc[pd.MultiIndex.from_frame(p[["approach_id", "bin"]])]
    bad = (flag["dark"] | flag["low_light"]).to_numpy()
    assert bad.any()
    p.loc[bad, "y_hat"] += 1000
    r = score(p, d, "B")
    s = r["summary"]
    main = s[(s["variant"] == "main") & (s["group"] == "pooled") & (s["subset"] == "held_out_site")]
    app = s[(s["variant"] == "appendix") & (s["group"] == "pooled") & (s["subset"] == "held_out_site")]
    assert main["MAE"].iloc[0] == 0
    assert app["MAE"].iloc[0] > 0 and app["n"].iloc[0] > main["n"].iloc[0]


def test_breakdowns_present(d, truth):
    r = score(_perfect(d, truth, "A"), d, "A")
    by = set(r["breakdowns"]["by"])
    assert {"block", "site", "hour", "neighbours"} <= by
    levels = set(r["breakdowns"].query("by == 'block'")["level"])
    assert levels == {"short (<75 min)", "long (>=75 min)"}
    rc = score(_perfect(d, truth, "C"), d, "C")
    assert set(rc["breakdowns"].query("by == 'horizon'")["level"]) == {"1", "2", "4"}


def test_task_b_scale_free_metrics(d, truth):
    p = _perfect(d, truth, "B")
    h = score(p, d, "B")["headline"]
    assert h["MAE_norm"] == 0 and h["RMSE_norm"] == 0 and h["MAE_oracle_scale"] == 0
    p2 = p.copy()
    p2["y_hat"] = p2["y_hat"] * 2 + 0.0  # right shape, wrong level
    h2 = score(p2, d, "B")["headline"]
    assert h2["MAE"] > 0 and h2["MAE_norm"] > 0
    assert h2["MAE_oracle_scale"] < 1e-9  # oracle rescaling removes a pure level error


def test_prediction_rows_cover_requirements(d, truth):
    from src.evaluate import prediction_rows
    r = prediction_rows(d, "A", "test", seed=0)
    assert len(r) == len(S.load_gap_masks("test", 0))
    rb = prediction_rows(d, "B", "test", fold=0)
    assert set(rb["approach_id"]) == set(S.load_folds()[0].scored) | {S.NEW_CAMERA}


def test_paired_bootstrap_self_is_zero(d, truth, tmp_path):
    """A run compared with itself: difference 0, CI [0, 0]; and the bootstrap sees the sign."""
    from src.evaluate import paired_bootstrap
    req = S.load_forecast_origins("test").rename(columns={"target_bin": "bin"})
    y = truth.reindex(pd.MultiIndex.from_frame(req[["approach_id", "bin"]])).fillna(0).to_numpy()
    base = pd.DataFrame({"task": "C", "fold": None, "seed": None, "horizon": req["horizon"],
                         "approach_id": req["approach_id"], "bin": req["bin"]})
    runs = {}
    for name, f, seeds in (("good", 1.05, [None]), ("bad", 1.3, [0, 1])):
        p = pd.concat([base.assign(y_hat=y * f + (s or 0), seed=s) for s in seeds], ignore_index=True)
        (tmp_path / name).mkdir()
        p.to_parquet(tmp_path / name / "predictions.parquet")
        runs[name] = tmp_path / name
    r = paired_bootstrap(runs["bad"], runs["bad"], "C", n=200, data=d)
    assert set(r["group"]) == {"pooled", "horizon=1", "horizon=2", "horizon=4"}
    assert (r["diff"] == 0).all() and (r["ci_lo"] == 0).all() and (r["ci_hi"] == 0).all()
    r = paired_bootstrap(runs["good"], runs["bad"], "C", n=200, data=d)
    assert (r["diff"] < 0).all() and (r["ci_hi"] < 0).all() and (r["p_a_better"] == 1).all()


def test_leaderboard_keeps_one_task_c_model_per_loss(tmp_path):
    """Learned Task C runs are keyed model@loss: a WAPE-loss re-run does not supersede the Huber
    run, while a second run with the same loss does; find_run('<name>@<loss>') finds each."""
    import json
    from src.evaluate import find_run, rebuild_leaderboard
    runs = tmp_path / "runs"
    for name, loss, w in [("20260101-0000_model_C_gru", "huber", 0.15),
                          ("20260102-0000_model_C_gru", "wape", 0.14),
                          ("20260103-0000_model_C_gru", "wape", 0.13),
                          ("20260101-0000_baseline_C_ha_decay", None, 0.149)]:
        p = runs / name
        p.mkdir(parents=True)
        (p / "metrics.json").write_text(json.dumps({"C_test": {"WAPE": w}}))
        cfg = {"git_commit": "abc1234", **({"hyperparameters": {"loss": loss}} if loss else {})}
        (p / "config.json").write_text(json.dumps(cfg))
    lb = rebuild_leaderboard(runs, tmp_path / "lb.csv").set_index("model")["WAPE"]
    assert lb.to_dict() == {"baseline_C_ha_decay": 0.149, "model_C_gru@huber": 0.15, "model_C_gru@wape": 0.13}
    assert (runs / "20260102-0000_model_C_gru" / "SUPERSEDED").exists()
    assert not (runs / "20260101-0000_model_C_gru" / "SUPERSEDED").exists()
    assert find_run("model_C_gru@huber", runs).name == "20260101-0000_model_C_gru"
    assert find_run("model_C_gru@wape", runs).name == "20260103-0000_model_C_gru"
    # Task A learned runs are keyed by loss as well
    p = runs / "20260104-0000_model_A_mlp"
    p.mkdir()
    (p / "metrics.json").write_text(json.dumps({"A_test": {"WAPE": 0.19}}))
    (p / "config.json").write_text(json.dumps({"git_commit": "abc1234", "hyperparameters": {"loss": "huber"}}))
    assert "model_A_mlp@huber" in set(rebuild_leaderboard(runs, tmp_path / "lb.csv")["model"])


def test_paired_bootstrap_task_a_averages_mask_and_training_seeds(d, truth, tmp_path):
    """Task A: frames per (training seed, mask seed); a run against itself gives 0 with CI [0, 0];
    the WAPE is the mean over mask seeds (and training seeds) of each one's own WAPE."""
    from src.evaluate import paired_bootstrap
    parts = []
    for seed in S.SEEDS:
        m = S.load_gap_masks("test", seed)
        y = truth.reindex(pd.MultiIndex.from_frame(m[["approach_id", "bin"]])).fillna(0).to_numpy()
        parts.append(pd.DataFrame({"task": "A", "fold": None, "seed": seed, "horizon": None,
                                   "approach_id": m["approach_id"], "bin": m["bin"], "y": y}))
    base = pd.concat(parts, ignore_index=True)
    runs = {}
    for name, f, ts in (("good", [1.05], [None]), ("bad", [1.2, 1.4], [0, 1])):
        p = pd.concat([base.assign(y_hat=base["y"] * fi, train_seed=t) for fi, t in zip(f, ts)], ignore_index=True)
        if ts == [None]:
            p = p.drop(columns="train_seed")
        (tmp_path / name).mkdir()
        p.drop(columns="y").to_parquet(tmp_path / name / "predictions.parquet")
        runs[name] = tmp_path / name
    r = paired_bootstrap(runs["bad"], runs["bad"], "A", n=200, data=d)
    assert list(r["group"]) == ["pooled", "short", "long"]
    assert (r["diff"] == 0).all() and (r["ci_lo"] == 0).all() and (r["ci_hi"] == 0).all()
    r = paired_bootstrap(runs["good"], runs["bad"], "A", n=200, data=d).set_index("group")
    assert (r["diff"] < 0).all() and (r["ci_hi"] < 0).all()
    # y_hat = f * y on main bins: each frame's WAPE is |f - 1| (where y > 0), so the means are exact
    np.testing.assert_allclose(r.loc["pooled", "WAPE_a"], 0.05, rtol=1e-9)
    np.testing.assert_allclose(r.loc["pooled", "WAPE_b"], 0.3, rtol=1e-9)
