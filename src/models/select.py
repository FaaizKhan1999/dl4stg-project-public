"""Hyperparameter selection and final refit for learned models (eval-protocol "Tuning rule").

    R = Runner(data, "A")
    sel = select(R, cls, grid)                      # fit on train_tune, early-stop + choose on
                                                    # val1 + val2 (pooled error, all seeds/folds)
    models = final_fit(R, cls, sel["hp"], sel["epochs"])   # refit on train, same epoch count
    pred = R.predict(models, "test")                # test once

Tuning never builds a test tensor: tuning fits use train_tune, and only the val1 / val2 rows are
predicted and scored.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import evaluate as E
from src import splits as S
from src.data.features import build_features
from src.models.train import train

FIT_PERIOD = {"val": "train_tune", "val2": "train_tune", "test": "train"}
TIE_TOL = 1e-3  # within 0.1% of the best pooled validation error -> simplest (earliest) setting


class PooledError:
    """Total absolute error over the main scored bins of one split, summed over seeds (A),
    folds (B; on counts divided by the approach's training median, held-out sites only) or
    horizons (C). Same number as run_baselines.pooled_error(score(...)), without the
    breakdowns, so it can run every epoch. Evaluation code: the truth stays here."""

    def __init__(self, data: dict, task: str, split: str):
        req = E._required(data, task, split)
        req = req[req["in_main"]]
        if task == "B":
            req = req[req["subset"] == "held_out_site"].copy()
            req["scale"] = req["approach_id"].map(E.train_median(data))
            req = req[req["scale"] > 0]
        self.task, self.split = task, split
        self.key = E._key(task)
        self.req = req[self.key + ["y"] + (["scale"] if task == "B" else [])].reset_index(drop=True)
        for k in self.key[:1]:
            self.req[k] = self.req[k].astype("Int64")

    def __call__(self, pred: pd.DataFrame) -> tuple[float, float]:
        """(total absolute error, total truth) -> their ratio is the pooled WAPE."""
        p = E._norm_pred(pred, self.task)
        p[self.key[0]] = p[self.key[0]].astype("Int64")
        j = self.req.merge(p[self.key + ["y_hat"]], on=self.key, how="left")
        if j["y_hat"].isna().any():
            raise E.MissingPredictions(f"{int(j['y_hat'].isna().sum())} scored bins without prediction")
        e, y = (j["y_hat"] - j["y"]).abs(), j["y"]
        if self.task == "B":
            e, y = e / j["scale"], y / j["scale"]
        return float(e.sum()), float(y.sum())


class Runner:
    """Inputs, features and rows per seed (A) / fold (B) and fit period, built once; creates
    model replicas, predicts a split and computes the pooled validation error.

    Task A, train_seeds given: one model per TRAINING seed (inputs of mask seed seeds[0]; the
    training data does not depend on the mask seed, since the frozen masks lie outside the fit
    periods and are never targets), each predicting every mask seed (column train_seed). Without
    train_seeds: one model per mask seed, trained with that seed (the earlier convention).

    Task B, train_seeds given: one model per (fold, training seed); the models of one training
    seed together predict every fold (column train_seed). Without: one model per fold, seed
    seeds[0]."""

    def __init__(self, data: dict, task: str, seeds=None, train_seeds=None, fit_periods: dict | None = None,
                 val_windows=None, test_split: str = "test"):
        """fit_periods / val_windows / test_split: other windows than the main ones (learning curve,
        rolling origin): split -> period the models of that split are fitted on; the windows of
        the pooled validation error; the split predicted by the final fit."""
        self.d, self.task = data, task
        self.fit = {**FIT_PERIOD, **(fit_periods or {})}
        self.val_windows = tuple(val_windows or S.VAL_WINDOWS)
        self.test_split = test_split
        self.seeds = list(seeds if seeds is not None else (S.SEEDS if task == "A" else (0,)))
        self.train_seeds = list(train_seeds) if (train_seeds and task in ("A", "B")) else None
        self._ctx, self._err = {}, {}
        self.folds = S.load_folds() if task == "B" else None

    # ---------------------------------------------------------------- contexts
    def ctx(self, split: str, key: int):
        """(inputs, features, rows or batch) for `split`, with features fitted on
        FIT_PERIOD[split]. key = seed (A), fold (B), ignored (C)."""
        k = (split, key)
        if k not in self._ctx:
            fit = self.fit[split]
            if self.task == "A":
                inp = S.model_inputs(self.d, "A", mask=S.load_gap_masks(split, key))
                self._ctx[k] = (inp, build_features(inp, fit),
                                E.prediction_rows(self.d, "A", split, seed=key))
            elif self.task == "B":
                ik = ("inputs", key)
                if ik not in self._ctx:
                    self._ctx[ik] = S.model_inputs(self.d, "B", fold=key)
                inp = self._ctx[ik]
                fk = ("F", key, fit)
                if fk not in self._ctx:
                    self._ctx[fk] = build_features(inp, fit)
                self._ctx[k] = (inp, self._ctx[fk], E.prediction_rows(self.d, "B", split, fold=key))
            else:
                if ("inputs", 0) not in self._ctx:
                    self._ctx[("inputs", 0)] = S.model_inputs(self.d, "C")
                inp = self._ctx[("inputs", 0)]
                fk = ("F", fit)
                if fk not in self._ctx:
                    self._ctx[fk] = build_features(inp, fit)
                batch = S.forecast_batches(self.d, split, origins=S.load_forecast_origins(split))
                self._ctx[k] = (inp, self._ctx[fk], batch)
        return self._ctx[k]

    def train_batch(self, period: str):
        k = ("train_batch", period)
        if k not in self._ctx:
            self._ctx[k] = S.forecast_batches(self.d, period, include_target=True)
        return self._ctx[k]

    @property
    def tune_period(self) -> str:
        return self.fit[self.val_windows[0]]

    @property
    def final_period(self) -> str:
        return self.fit[self.test_split]

    def keys(self):
        return [f.fold for f in self.folds] if self.task == "B" else self.seeds

    # ---------------------------------------------------------------- replicas
    def replicas(self, cls, hp: dict, period: str) -> list:
        """Prepared (untrained) models: one per seed (A, C) or per fold (B, seed = seeds[0]).
        Their inputs come from the split scored after fitting on `period`."""
        split = self.val_windows[0] if period == self.tune_period else self.test_split
        out = []
        if self.train_seeds and self.task == "B":
            for ts in self.train_seeds:
                for key in self.keys():
                    inp, F, _ = self.ctx(split, key)
                    m = cls(seed=ts, **hp)
                    m.prepare(inp, F, period)
                    m.key = key
                    out.append(m)
            return out
        if self.train_seeds:
            inp, F, _ = self.ctx(split, self.seeds[0])
            for ts in self.train_seeds:
                m = cls(seed=ts, **hp)
                m.prepare(inp, F, period)
                m.key = ts
                out.append(m)
            return out
        for key in self.keys():
            seed = key if self.task != "B" else self.seeds[0]
            inp, F, _ = self.ctx(split, key)
            m = cls(seed=seed, **hp)
            ctx = {"train_batch": self.train_batch(period)} if self.task == "C" else {}
            m.prepare(inp, F, period, **ctx)
            m.key = key
            out.append(m)
        return out

    def by_seed(self, models: list) -> list[list]:
        """Models grouped by training seed: Task B with train_seeds, one group per seed (all its
        folds); otherwise one group per model."""
        if self.train_seeds and self.task == "B":
            return [[m for m in models if m.seed == ts] for ts in self.train_seeds]
        return [[m] for m in models]

    def predict(self, models: list, split: str) -> pd.DataFrame:
        parts = []
        if self.train_seeds and self.task == "B":   # each fold's model predicts its fold
            for m in models:
                inp, F, rows = self.ctx(split, m.key)
                parts.append(m.predict(inp, F, rows, fold=m.key).assign(train_seed=m.seed))
            return pd.concat(parts, ignore_index=True)
        if self.train_seeds:   # every model predicts every mask seed
            for m in models:
                for k in self.seeds:
                    inp, F, rows = self.ctx(split, k)
                    parts.append(m.predict(inp, F, rows, seed=k).assign(train_seed=m.seed))
            return pd.concat(parts, ignore_index=True)
        for m in models:
            inp, F, rows = self.ctx(split, m.key)
            if self.task == "A":
                parts.append(m.predict(inp, F, rows, seed=m.key))
            elif self.task == "B":
                parts.append(m.predict(inp, F, rows, fold=m.key))
            else:
                parts.append(m.predict(rows, F))
        if self.task == "C":  # same rows for every seed: the seed-mean prediction
            p = parts[0].copy()
            p["y_hat"] = np.mean([q["y_hat"].to_numpy() for q in parts], axis=0)
            return p
        return pd.concat(parts, ignore_index=True)

    def mean_prediction(self, models: list, split: str) -> pd.DataFrame:
        """The models' averaged prediction (Task C, and Task A with training seeds)."""
        p = self.predict(models, split)
        if self.train_seeds:
            k = "fold" if self.task == "B" else "seed"
            p = (p.groupby([k, "approach_id", "bin"], sort=False, as_index=False)
                 .agg({**{c: "first" for c in p.columns if c not in (k, "approach_id", "bin", "y_hat", "train_seed")},
                       "y_hat": "mean"}))[[c for c in p.columns if c != "train_seed"]]
        return p

    def pooled(self, pred: pd.DataFrame, split: str) -> tuple[float, float]:
        if split not in self._err:
            self._err[split] = PooledError(self.d, self.task, split)
        return self._err[split](pred)

    def val_error(self, models: list) -> tuple[float, dict]:
        """Pooled validation error: total absolute error over val1 + val2 (all seeds / folds /
        horizons; Task C: summed over the training seeds); info = WAPE per window."""
        total, info = 0.0, {}
        for w in self.val_windows:
            if self.task == "C" or self.train_seeds:  # one model (B: set of folds) per training seed: sum
                e, y = map(sum, zip(*(self.pooled(self.predict(g, w), w) for g in self.by_seed(models))))
            else:
                e, y = self.pooled(self.predict(models, w), w)
            total += e
            info[w] = round(e / y, 5)
        return total, info


# ------------------------------------------------------------------ selection and refit
def tune(R: Runner, cls, hp: dict, log=print) -> dict:
    t0 = time.time()
    models = R.replicas(cls, hp, R.tune_period)
    h = train(models, val_error=R.val_error, log=log)
    return {"hp": hp, "epochs": h.best_epoch, "val_pooled_abs_error": h.best_val,
            "val_wape_per_window": h.best_info, "stopped_early": h.stopped_early,
            "time_limited": h.time_limited,
            "history": h.epochs, "seconds": round(time.time() - t0, 1)}


def select(R: Runner, cls, grid: list[dict], log=print) -> dict:
    """Smallest pooled validation error; within TIE_TOL of it, the earliest (simplest) entry.
    Returns the chosen trial plus every trial."""
    trials = []
    for hp in grid:
        if log:
            log(f"  tuning {cls.name} {R.task} {hp}")
        trials.append(tune(R, cls, hp, log))
    best = min(t["val_pooled_abs_error"] for t in trials)
    chosen = next(t for t in trials if t["val_pooled_abs_error"] <= best * (1 + TIE_TOL))
    return {**chosen, "trials": trials}


def final_fit(R: Runner, cls, hp: dict, epochs: int, log=print) -> tuple[list, dict]:
    """Refit on the full training period with the selected settings and epoch count."""
    t0 = time.time()
    models = R.replicas(cls, hp, R.final_period)
    h = train(models, epochs=epochs, log=log)
    return models, {"history": h.epochs, "seconds": round(time.time() - t0, 1)}
