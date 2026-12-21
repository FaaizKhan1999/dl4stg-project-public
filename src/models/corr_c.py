"""Task C correction models: a learned correction on top of ridge_ar_l1's forecast.

    tcn_corr   the pooled TCN (tcn.py) + ridge_ar_l1's forecast as an input feature
    mlp_corr   the Task C MLP (mlp.py) + the same feature

ridge_ar_l1 (src.baselines.forecasting.PooledLADAR, L1 penalty `ridge_alpha`, its selected value
1e-3 by default) is fitted on the model's own fit period (train_tune when tuning, train for the
final fit), from the same training batch as the network. Its forecast of every case and horizon
is computed from the case's own window, lags and target-bin calendar only (the same inputs the
baseline reads; nothing after the origin), and expressed as a normalised deviation r_ridge from
the HA at the target, like the network's output.
    input    r_ridge per horizon is appended to the target-bin features (TCN: one more feature
             per head; MLP: H more inputs), clipped to +-DEV_CLIP
    output   r = r_ridge + net(...): the network predicts the residual (true - ridge_ar_l1); the
             last layer starts at 0, so an untrained model predicts ridge_ar_l1's forecast
    loss     as the base models (WAPE on counts, observed targets only)
The ridge coefficients are stored in dims (saved with the weights), so a loaded model
reproduces its predictions.

Training cases (cross-fitted, chunk 8c): the fit period's days are split into N_BLOCKS = 5
contiguous day-blocks; each block's ridge forecasts come from ridge_ar_l1 (same alpha) fitted on
the other four blocks (ridge_crossfit_forecast). The network therefore learns to correct
out-of-sample ridge forecasts, as it sees at validation and test time, where the forecasts come
from the ridge fitted on the whole fit period (as before). Before chunk 8c the training cases'
forecasts were in-sample (runs relabelled ...@insample); `crossfit: False` restores that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.linear_model import QuantileRegressor

from src.baselines.forecasting import PooledLADAR, _ridge_X, target_ha
from src import splits as S
from src.models import data as D
from src.models.mlp import MLPForecast, _t
from src.models.registry import register
from src.models.tcn import TCNForecast

RIDGE_ALPHA = 1e-3      # ridge_ar_l1's selected L1 penalty (baseline run, pooled validation error)
N_BLOCKS = 5            # contiguous day-blocks of the fit period for the cross-fitted forecasts


def ridge_coefs(inputs, features, train_batch, period: str = "train", alpha: float = RIDGE_ALPHA) -> dict:
    """ridge_ar_l1 fitted on `period` -> {horizon: [coef..., intercept]} (JSON-serialisable)."""
    m = PooledLADAR(alpha=alpha).fit(inputs, features, period, train_batch=train_batch)
    return {str(h): np.r_[r.coef_, r.intercept_].tolist() for h, r in m.models.items()}


def ridge_forecast(coefs: dict, batch, features) -> np.ndarray:
    """ridge_ar_l1's forecast (counts, >= 0) of every batch row, as PooledLADAR.predict: the
    target HA where the regression has no input."""
    X = _ridge_X(batch, features)
    ids = batch.origins["approach_id"].to_numpy()
    h = batch.origins["horizon"].to_numpy()
    z = np.full(len(batch.origins), np.nan)
    for hz, c in coefs.items():
        sel = h == int(hz)
        c = np.asarray(c)
        z[sel] = X[sel] @ c[:-1] + c[-1]
    ha = target_ha(batch, features)
    y = ha + z * features.scale(ids)
    return np.maximum(np.where(np.isfinite(y), y, ha), 0)


def day_blocks(days, n_blocks: int = N_BLOCKS) -> list[np.ndarray]:
    """The sorted distinct days split into n_blocks contiguous blocks (sizes differ by <= 1)."""
    return [b for b in np.array_split(np.array(sorted(set(days))), n_blocks) if len(b)]


def ridge_crossfit_forecast(inputs, features, train_batch, period: str = "train", alpha: float = RIDGE_ALPHA,
                            n_blocks: int = N_BLOCKS, fraction: float = 1.0) -> np.ndarray:
    """Cross-fitted ridge_ar_l1 forecasts (counts, >= 0) of every row of the training batch: the
    rows of each contiguous day-block (day of the origin = day of the target) are forecast by
    ridge_ar_l1 fitted, per horizon, on the rows of the other blocks only. Same features, targets,
    row weights and solver as PooledLADAR.fit; the target HA where the regression has no input.
    fraction < 1 (PEMS08 only, chunk 12: the exact LAD fit is too slow on all rows): each block's
    fit uses a fixed random share of its rows (rng seeded by block and horizon); 1 = every row."""
    F, tb = features, train_batch
    X = _ridge_X(tb, F)
    ids = tb.origins["approach_id"].to_numpy()
    s = F.scale(ids)
    ha = target_ha(tb, F)
    y = (tb.y - ha) / np.where(s > 0, s, np.nan)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    h = tb.origins["horizon"].to_numpy()
    day = pd.DatetimeIndex(tb.origins["origin_bin"]).tz_convert(S.TZ).normalize().to_numpy()
    z = np.full(len(h), np.nan)
    for b, block in enumerate(day_blocks(day, n_blocks)):
        inb = np.isin(day, block)
        for hz in np.unique(h):
            fit = ok & ~inb & (h == hz)
            if fraction < 1:
                idx = np.flatnonzero(fit)
                keep = np.random.default_rng([b, int(hz)]).choice(idx, int(round(fraction * len(idx))), replace=False)
                fit = np.zeros_like(fit)
                fit[keep] = True
            pred = inb & (h == hz)
            if pred.any() and fit.any():
                m = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs").fit(X[fit], y[fit], sample_weight=s[fit])
                z[pred] = m.predict(X[pred])
    out = ha + z * s
    return np.maximum(np.where(np.isfinite(out), out, ha), 0)


def dev_from_forecast(y: np.ndarray, d: D.TaskCData) -> np.ndarray:
    """[cases, H] forecasts of the batch rows (counts) as normalised deviations from the HA at the
    target (0 where a horizon has no row or no scale)."""
    R = np.zeros(d.y.shape, np.float32)
    rc, rh = d.row_case, d.row_h
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (y - d.base[rc, rh]) / d.scale[rc]
    R[rc, rh] = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    return R


def ridge_dev(coefs: dict, batch, features, d: D.TaskCData) -> np.ndarray:
    """[cases, H] the ridge (coefficients `coefs`) forecast as a normalised deviation."""
    return dev_from_forecast(ridge_forecast(coefs, batch, features), d)


class RidgeCorrection:
    """Mixin: the ridge set-up, the per-dataset ridge deviations and the zero-started head."""

    def ridge_setup(self, inputs, features, train_period, train_batch, d):
        alpha = float(self.hp["ridge_alpha"])
        self.dims["ridge"] = D.cached(ridge_coefs, inputs, features, train_batch, period=train_period, alpha=alpha)
        if self.hp["crossfit"]:
            y = D.cached(ridge_crossfit_forecast, inputs, features, train_batch, period=train_period, alpha=alpha,
                         fraction=float(self.hp.get("crossfit_fraction", 1.0)))
            self._R = {id(d): dev_from_forecast(y, d)}
        else:
            self._R = {id(d): ridge_dev(self.dims["ridge"], train_batch, features, d)}

    def R_for(self, d, batch=None, features=None) -> np.ndarray:
        if id(d) not in self._R:
            if len(self._R) > 8:
                self._R = {}
            self._R[id(d)] = ridge_dev(self.dims["ridge"], batch, features, d)
        return self._R[id(d)]

    @staticmethod
    def zero_last(module: nn.Module):
        last = [m for m in module.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @staticmethod
    def feat(R) -> np.ndarray:
        return np.clip(R, -D.DEV_CLIP, D.DEV_CLIP).astype(np.float32)


@register("tcn_corr")
class TCNCorr(RidgeCorrection, TCNForecast):
    name = "tcn_corr"
    DEFAULTS = {**TCNForecast.DEFAULTS, "ridge_alpha": RIDGE_ALPHA, "crossfit": True, "crossfit_fraction": 1.0}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._R = {}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        d = super().build_data(inputs, features, train_period, train_batch=train_batch, **ctx)
        self.dims["n_target"] += 1
        self.ridge_setup(inputs, features, train_period, train_batch, d)
        return d

    def build_net(self):
        net = super().build_net()
        for h in net.heads:
            self.zero_last(h)
        return net

    def tensors(self, d, idx) -> tuple:
        seq, static, target = d.case_inputs(idx)
        R = self._R[id(d)][np.asarray(idx)]
        target = np.concatenate([target, self.feat(R)[..., None]], axis=-1)
        return (torch.from_numpy(seq), torch.from_numpy(static), torch.from_numpy(target),
                torch.from_numpy(d.node[idx].astype(np.int64)), torch.from_numpy(R))

    def batches(self, epoch):
        d = self.data
        for idx in torch.randperm(len(d), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            y = d.y[i]
            s, base = (torch.from_numpy(a) for a in d.case_norm(i))
            yield (*self.tensors(d, i), torch.from_numpy(np.nan_to_num(y).astype(np.float32)),
                   torch.from_numpy(np.isfinite(y)), s, base)

    def batch_loss(self, b):
        *x, R, y, m, s, base = b
        return self.loss(self.net(*x) + R, y, m, s, base)

    def predict_deviation(self, d) -> np.ndarray:
        def run():
            out = []
            for i in np.array_split(np.arange(len(d)), max(1, int(np.ceil(len(d) / 8192)))):
                *x, R = self.tensors(d, i)
                out.append((self.net(*x) + R).numpy())
            return np.concatenate(out) if out else np.zeros((0, len(d.horizons)))
        return self._eval(run)

    def predict(self, batch, features, **kw):
        d = D.cached(D.task_c_data, batch, features)
        self.R_for(d, batch, features)
        return super().predict(batch, features, **kw)


@register("mlp_corr")
class MLPCorr(RidgeCorrection, MLPForecast):
    name = "mlp_corr"
    DEFAULTS = {**MLPForecast.DEFAULTS, "ridge_alpha": RIDGE_ALPHA, "crossfit": True}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._R = {}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        d = super().build_data(inputs, features, train_period, train_batch=train_batch, **ctx)
        self.dims["n_in"] += self.dims["n_out"]
        self.ridge_setup(inputs, features, train_period, train_batch, d)
        return d

    def build_net(self):
        net = super().build_net()
        self.zero_last(net)
        return net

    def xr(self, d, idx) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(idx)
        R = self._R[id(d)][idx]
        return np.concatenate([MLPForecast._x(d, idx), self.feat(R)], axis=1), R

    def batches(self, epoch):
        d = self.data
        y = d.y
        for idx in torch.randperm(len(d), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            s, base = d.case_norm(i)
            x, R = self.xr(d, i)
            yield (_t(x), _t(R), _t(np.nan_to_num(y[i])), torch.as_tensor(np.isfinite(y[i])), _t(s), _t(base))

    def batch_loss(self, b):
        x, R, y, m, s, base = b
        return self.loss(self.net(x) + R, y, m, s, base)

    def predict(self, batch, features, **_):
        from src.baselines.common import pred_frame
        d = D.cached(D.task_c_data, batch, features)
        self.R_for(d, batch, features)
        x, R = self.xr(d, np.arange(len(d)))
        r = self._eval(lambda: self.net(_t(x)).numpy()) + R
        yc = d.to_counts(r)[d.row_case, d.row_h]
        base = d.base[d.row_case, d.row_h]
        y = np.where(np.isfinite(yc), yc, base)
        rows = batch.origins.rename(columns={"target_bin": "bin"})
        out = pred_frame("C", rows, np.maximum(np.nan_to_num(y), 0))
        out["horizon"] = batch.origins["horizon"].to_numpy()
        return out
