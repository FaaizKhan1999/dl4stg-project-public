"""Refits of the chosen models on other windows (chunk 10: learning curve, rolling origin).

    learned_refit(d, "C", "tcn_corr@wape", fit_periods={...}, val_windows=(...), test_split="test")
    baseline_refit(d, "A", "hybrid_interp_lowrank", period="train_last14", test_split="test")
    route_refit(d, grin_pred, fit_period, test_split, tau=120)

A learned model keeps its chosen hyperparameters (its latest run's config); only the epoch count
is re-selected, by early stopping on the pooled validation error of `val_windows` with the
models fitted on fit_periods[val_windows[0]], then refitted on fit_periods[test_split] for that
many epochs (select.select / final_fit with a Runner on those windows). Baselines keep their
chosen hyperparameters and are fitted on the given period. Predictions are returned per training
seed (column `train_seed` for Task A, `seed` for Task C) and nothing is saved as a run.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.baselines import forecasting as FC
from src.baselines import gap_filling as GF
from src.evaluate import find_run, score
from src.models import registry
from src.models.select import Runner, final_fit, select

BASELINES = {"A": {"hybrid_interp_lowrank": GF.HybridInterpLowRank, "day_scaled_ha": GF.DayScaledHA,
                   "linear_interp": GF.LinearInterpolation},
             "C": {"ridge_ar_l1": FC.PooledLADAR, "ha_decay": FC.HADecay}}
KEY_A = ["seed", "approach_id", "bin"]


def run_config(task: str, name: str) -> dict:
    run = find_run(f"model_{task}_{name}" if "@" in name else f"baseline_{task}_{name}")
    return json.loads((run / "config.json").read_text())


def learned_refit(d, task: str, name: str, fit_periods: dict, val_windows, test_split: str, log=None) -> dict:
    """{'pred': per-seed test predictions, 'epochs', 'time_limited', 'seconds'}."""
    cfg = run_config(task, name)
    hp = dict(cfg["hyperparameters"])
    if cfg.get("label") == "insample" and "crossfit" not in hp:
        hp["crossfit"] = False
    cls = registry.get(cfg["model"], task)
    R = Runner(d, task, seeds=cfg.get("seeds"), train_seeds=cfg.get("train_seeds"), fit_periods=fit_periods,
               val_windows=val_windows, test_split=test_split)
    t0 = time.time()
    sel = select(R, cls, [hp], log=log)
    t1 = time.time()
    models, _ = final_fit(R, cls, hp, sel["epochs"], log=log)
    if task == "C":
        parts = []
        for m in models:
            _, F, batch = R.ctx(test_split, m.key)
            parts.append(m.predict(batch, F).assign(seed=m.seed))
        pred = pd.concat(parts, ignore_index=True)
    else:
        pred = R.predict(models, test_split)
    return {"pred": pred, "epochs": sel["epochs"], "time_limited": bool(sel.get("time_limited")),
            "val_pooled_abs_error": sel["val_pooled_abs_error"], "seconds_tuning": round(t1 - t0, 1),
            "seconds": round(time.time() - t0, 1), "runner": R,
            "history": [{"epoch": h["epoch"], "train_loss": h["train_loss"], "val_error": h.get("val_error"),
                         "val_info": h.get("val_info")} for h in sel["history"]]}


def learned_fixed_epochs(d, task: str, name: str, fit_periods: dict, test_split: str, epochs: int) -> pd.DataFrame:
    """Per-seed test predictions of the model refitted on fit_periods[test_split] for a GIVEN epoch
    count (sensitivity check; no selection)."""
    cfg = run_config(task, name)
    cls = registry.get(cfg["model"], task)
    R = Runner(d, task, seeds=cfg.get("seeds"), train_seeds=cfg.get("train_seeds"), fit_periods=fit_periods,
               test_split=test_split)
    models, _ = final_fit(R, cls, dict(cfg["hyperparameters"]), epochs, log=None)
    if task == "C":
        parts = []
        for m in models:
            _, F, batch = R.ctx(test_split, m.key)
            parts.append(m.predict(batch, F).assign(seed=m.seed))
        return pd.concat(parts, ignore_index=True)
    return R.predict(models, test_split)


def baseline_refit(d, task: str, name: str, period: str, test_split: str, R: Runner | None = None) -> pd.DataFrame:
    """Test predictions of a baseline (chosen hyperparameters) fitted on `period`."""
    hp = run_config(task, name).get("hyperparameters") or {}
    cls = BASELINES[task][name]
    R = R or Runner(d, task, fit_periods={test_split: period}, test_split=test_split)
    if task == "C":
        inp, F, batch = R.ctx(test_split, 0)
        return cls(**hp).fit(inp, F, period, train_batch=R.train_batch(period)).predict(batch, F)
    parts = []
    for seed in R.seeds:
        inp, F, rows = R.ctx(test_split, seed)
        parts.append(cls(**hp).fit(inp, F, period).predict(inp, F, rows, seed=seed))
    return pd.concat(parts, ignore_index=True)


def ensemble(pred: pd.DataFrame, task: str) -> pd.DataFrame:
    """Average of the training seeds' predictions (one row per key)."""
    col = "train_seed" if task == "A" else "seed"
    if col not in pred or pred[col].isna().all():
        return pred
    key = KEY_A if task == "A" else ["horizon", "approach_id", "bin"]
    first = {c: "first" for c in pred.columns if c not in key + ["y_hat", col]}
    out = pred.groupby(key, sort=False, as_index=False).agg({**first, "y_hat": "mean"})
    return out if task == "A" else out.assign(seed=np.nan)


def route(interp: pd.DataFrame, grin: pd.DataFrame, gap: np.ndarray, tau: int) -> pd.DataFrame:
    """interp's rows; y_hat from interp where the visible gap < tau, else from grin."""
    g = interp[KEY_A].merge(grin[KEY_A + ["y_hat"]], on=KEY_A, how="left")["y_hat"].to_numpy()
    if np.isnan(g).any():
        raise ValueError(f"{int(np.isnan(g).sum())} rows without a GRIN prediction")
    out = interp.copy()
    out["y_hat"] = np.where(gap < tau, interp["y_hat"].to_numpy(), g)
    return out


def route_refit(d, grin_ens: pd.DataFrame, period: str, test_split: str, tau: int = 120,
                R: Runner | None = None) -> pd.DataFrame:
    """route_A on test_split: linear interpolation (fitted on `period`) where the visible gap is
    shorter than tau, the GRIN-correction ensemble elsewhere."""
    R = R or Runner(d, "A", fit_periods={test_split: period}, test_split=test_split)
    parts, gaps = [], []
    for seed in R.seeds:
        inp, F, rows = R.ctx(test_split, seed)
        parts.append(GF.LinearInterpolation().fit(inp, F, period).predict(inp, F, rows, seed=seed))
        gaps.append(GF.visible_gap_minutes(inp, rows))
    return route(pd.concat(parts, ignore_index=True), grin_ens, np.concatenate(gaps), tau)


def test_wape(pred: pd.DataFrame, d, task: str, split: str) -> list[float]:
    """Headline WAPE per training seed (one value for a single prediction): Task A the mean over
    the mask seeds (WAPE_seed_mean), Task C pooled over horizons."""
    col = "train_seed" if task == "A" else "seed"
    groups = [g.drop(columns=col) for _, g in pred.groupby(col)] if col in pred and pred[col].notna().any() else [pred]
    key = "WAPE_seed_mean" if task == "A" else "WAPE"
    out = []
    for g in groups:
        if task == "C" and "seed" not in g:
            g = g.assign(seed=np.nan)
        out.append(float(score(g, d, task, split)["headline"][key]))
    return out
