"""Task C baselines (forecasting). At prediction time they read ONLY a splits.ForecastBatch
(window <= origin, lags, target-bin calendar) plus training-period fits (profiles, coefficients).

Residual = count - historical average (HA, approach x is_sunday x bin, training period).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov
from sklearn.linear_model import QuantileRegressor, Ridge

from src.baselines.common import BINS_PER_DAY, Baseline, fallback, pred_frame
from src.data.features import _period

BIN = pd.Timedelta(minutes=15)


def window_ha(batch, F) -> np.ndarray:
    """HA at each window bin (origin - W + 1 .. origin), shape (N, W)."""
    W = batch.x.shape[1]
    ids = batch.origins["approach_id"].to_numpy()
    o = pd.DatetimeIndex(batch.origins["origin_bin"])
    return np.column_stack([F.ha(ids, o + k * BIN) for k in range(-W + 1, 1)])


def target_ha(batch, F) -> np.ndarray:
    return F.ha(batch.origins["approach_id"].to_numpy(), batch.origins["target_bin"])


def last_observed(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """value and age (bins before origin) of the last observed bin in each window."""
    W = x.shape[1]
    ok = np.isfinite(x)
    pos = np.where(ok, np.arange(W), -1).max(1)
    v = np.where(pos >= 0, x[np.arange(len(x)), np.maximum(pos, 0)], np.nan)
    return v, np.where(pos >= 0, W - 1 - pos, -1)


class _TaskC(Baseline):
    task = "C"

    def fit(self, inputs, features, train_period="train", train_batch=None):
        super().fit(inputs, features, train_period)
        return self

    def predict(self, batch, features, **_):
        y = fallback(self._predict(batch, features), target_ha(batch, features))
        rows = batch.origins.rename(columns={"target_bin": "bin"})
        out = pred_frame("C", rows, np.maximum(y, 0))
        out["horizon"] = batch.origins["horizon"].to_numpy()
        return out

    def params(self):
        return {"profile": self.F.profile.to_numpy()}


class LastValue(_TaskC):
    name = "last_value"

    def _predict(self, batch, F):
        return last_observed(batch.x)[0]


class HistoricalAverageC(_TaskC):
    name = "hist_avg"

    def _predict(self, batch, F):
        return target_ha(batch, F)


class SeasonalNaiveC(_TaskC):
    """Same bin yesterday, else a week earlier, else HA."""
    name = "seasonal_naive"

    def _predict(self, batch, F):
        return fallback(batch.lag1d, batch.lag7d)


class HADecay(_TaskC):
    """HA[t+h] + alpha^(h+k) * last observed residual, k = its age in bins (0 at the origin)."""
    name = "ha_decay"

    def __init__(self, alpha: float = 0.8):
        self.alpha = alpha

    def _predict(self, batch, F):
        Hw = window_ha(batch, F)
        r = batch.x - Hw
        v, age = last_observed(r)
        h = batch.origins["horizon"].to_numpy()
        adj = np.where(age >= 0, self.alpha ** (h + np.maximum(age, 0)) * np.nan_to_num(v), 0.0)
        return target_ha(batch, F) + adj


# ------------------------------------------------------------------ pooled ridge AR
def _ridge_X(batch, F) -> np.ndarray:
    ids = batch.origins["approach_id"].to_numpy()
    s = F.scale(ids)
    s = np.where(s > 0, s, np.nan)[:, None]
    r = (batch.x - window_ha(batch, F)) / s
    m = np.isfinite(r)
    key = pd.MultiIndex.from_arrays([ids, pd.DatetimeIndex(batch.origins["target_bin"])])
    t = F.table.reindex(key)
    cal = np.column_stack([
        t["slot_sin"], t["slot_cos"], t["is_sunday"], t["dark"], t["low_light"],
        t["minutes_to_sunset"] / 60, t["minutes_since_sunrise"] / 60,
        target_ha(batch, F) / s[:, 0],
    ])
    return np.column_stack([np.nan_to_num(r), m.astype(float), np.nan_to_num(cal)])


class PooledRidgeAR(_TaskC):
    """Per horizon, one ridge regression pooled over approaches:
    normalised window residuals (NaN -> 0) + their mask + target-bin calendar/light
    -> normalised residual at the target. Fitted on training-period batches."""
    name = "pooled_ridge_ar"

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, inputs, features, train_period="train", train_batch=None):
        super().fit(inputs, features, train_period)
        if train_batch is None:
            raise ValueError("PooledRidgeAR needs train_batch=forecast_batches(data, 'train', include_target=True)")
        X = _ridge_X(train_batch, features)
        ids = train_batch.origins["approach_id"].to_numpy()
        s = features.scale(ids)
        y = (train_batch.y - target_ha(train_batch, features)) / np.where(s > 0, s, np.nan)
        ok = np.isfinite(y) & np.isfinite(X).all(1)
        self.models = {}
        for h in sorted(train_batch.origins["horizon"].unique()):
            sel = ok & (train_batch.origins["horizon"].to_numpy() == h)
            self.models[int(h)] = self._fit_h(X[sel], y[sel], s[sel])
        return self

    def _fit_h(self, X, y, s):
        return Ridge(alpha=self.alpha).fit(X, y)

    def params(self):
        return {**super().params(), **{f"coef_h{h}": np.r_[m.coef_, m.intercept_]
                                       for h, m in self.models.items()}}

    def _predict(self, batch, F):
        X = _ridge_X(batch, F)
        ids = batch.origins["approach_id"].to_numpy()
        h = batch.origins["horizon"].to_numpy()
        z = np.full(len(batch), np.nan)
        for hz, m in self.models.items():
            sel = h == hz
            z[sel] = m.predict(X[sel])
        return target_ha(batch, F) + z * F.scale(ids)


class PooledLADAR(PooledRidgeAR):
    """ridge_ar_l1: the pooled ridge AR (same features, targets, one model per horizon) fitted on
    absolute error instead of squared error: least-absolute-deviation regression (median
    regression, sklearn QuantileRegressor, quantile 0.5, exact LP solver HiGHS) with an L1
    penalty `alpha` on the coefficients. Each row is weighted by its approach's scale s, so the
    fit minimises sum s * |z_hat - z| = sum |y_hat - y| on the training rows, i.e. WAPE (the
    WAPE loss of the learned models). Deterministic; every training row is used."""
    name = "ridge_ar_l1"

    def __init__(self, alpha: float = 1e-4):
        self.alpha = alpha

    def _fit_h(self, X, y, s):
        return QuantileRegressor(quantile=0.5, alpha=self.alpha, solver="highs").fit(X, y, sample_weight=s)


# ------------------------------------------------------------------ ARIMA on HA residuals
class ARIMAResidual(_TaskC):
    """Per approach, ARMA(p, q) + constant on normalised HA residuals of the training period
    (days joined by `gap` NaN bins so the night is a gap, not an adjacency); order by AIC.
    Forecasts run a Kalman filter over the 8-bin window only (from the stationary
    distribution), so no data before the window is used."""
    name = "arima_residual"

    ORDERS = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]

    def __init__(self, orders=None, gap: int = 20):
        self.orders = orders or self.ORDERS
        self.gap = gap

    def fit(self, inputs, features, train_period="train", train_batch=None, approaches=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        super().fit(inputs, features, train_period)
        t0 = time.time()
        lo, hi = _period(train_period)
        c = inputs["counts"]
        c = c[(c["bin"] >= lo) & (c["bin"] < hi)]
        ids = approaches or sorted(c["approach_id"].unique())
        self.ss, self.order, self.aic = {}, {}, {}
        for a in ids:
            g = c[c["approach_id"] == a].sort_values("bin")
            s = features.scale([a])[0]
            if not (s > 0):
                continue
            r = np.where(g["observed"], g["count"] - features.ha([a] * len(g), g["bin"]), np.nan) / s
            days = r.reshape(-1, BINS_PER_DAY)
            y = np.concatenate([np.r_[d, np.full(self.gap, np.nan)] for d in days])
            if np.isfinite(y).sum() < 200:
                continue
            best = None
            for p, q in self.orders:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        res = SARIMAX(y, order=(p, 0, q), trend="c").fit(disp=False, maxiter=200)
                    except (np.linalg.LinAlgError, ValueError):
                        continue
                if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
                    best = (res.aic, (p, q), res)
            if best is None:
                continue
            aic, order, res = best
            m = res.model
            m.update(res.params)
            ssm = m.ssm
            def mat(name, nd):  # time-invariant slice, whatever shape statsmodels returns
                x = np.asarray(ssm[name])
                return x[..., 0] if x.ndim > nd else x
            self.ss[a] = {"T": mat("transition", 2), "Z": mat("design", 2),
                          "R": mat("selection", 2), "Q": mat("state_cov", 2),
                          "c": mat("state_intercept", 1), "d": mat("obs_intercept", 1),
                          "H": mat("obs_cov", 2)}
            self.order[a], self.aic[a] = order, aic
        self.fit_seconds = time.time() - t0
        return self

    def params(self):
        out = super().params()
        for a, s in self.ss.items():
            out[f"T_{a}"] = s["T"]
            out[f"c_{a}"] = s["c"]
        return out

    def _predict(self, batch, F):
        ids = batch.origins["approach_id"].to_numpy()
        s = F.scale(ids)
        r = (batch.x - window_ha(batch, F)) / np.where(s > 0, s, np.nan)[:, None]
        h = batch.origins["horizon"].to_numpy()
        z = np.full(len(batch), np.nan)
        for a, m in self.ss.items():
            sel = np.flatnonzero(ids == a)
            if not len(sel):
                continue
            T, Z, R, Q, cst, d, H = (m[k] for k in "TZRQcdH")
            k = T.shape[0]
            RQR = R @ Q @ R.T
            x0 = np.linalg.solve(np.eye(k) - T, cst)
            P0 = solve_discrete_lyapunov(T, RQR)
            n = len(sel)
            x = np.repeat(x0[None], n, 0)
            P = np.repeat(P0[None], n, 0)
            for t in range(r.shape[1]):
                yt = r[sel, t]
                ob = np.isfinite(yt)
                if ob.any():
                    Zx = x[ob] @ Z[0] + d[0]
                    PZ = P[ob] @ Z[0]
                    Fv = PZ @ Z[0] + H[0, 0]
                    K = PZ / Fv[:, None]
                    x[ob] = x[ob] + K * (yt[ob] - Zx)[:, None]
                    P[ob] = P[ob] - K[:, :, None] * PZ[:, None, :]
                if t < r.shape[1] - 1:
                    x = x @ T.T + cst
                    P = T @ P @ T.T + RQR
            hs = h[sel]
            out = np.full(n, np.nan)
            xs = x.copy()
            for step in range(1, hs.max() + 1):
                xs = xs @ T.T + cst
                out[hs == step] = (xs @ Z[0] + d[0])[hs == step]
            z[sel] = out
        return target_ha(batch, F) + z * s


TASK_C = [LastValue, HistoricalAverageC, SeasonalNaiveC, HADecay, ARIMAResidual, PooledRidgeAR, PooledLADAR]
