"""Task B baselines (new sites): global profile, IDW, corridor neighbour, GP kriging.

The held-out site's counts are NaN in the inputs, so it has no profile or median of its own.
Every method predicts a *normalised* value (count / approach median) and multiplies by a
scale borrowed from visible approaches:
    scale = median of the training medians of visible approaches with the same road_class,
            else of all visible approaches.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from src.baselines.common import Baseline, Wide, distance_km, pred_frame, site_xy
from src.baselines.gap_filling import idw_predict
from src.data.features import _period


class _TaskB(Baseline):
    task = "B"

    def fit(self, inputs, features, train_period="train"):
        super().fit(inputs, features, train_period)
        a = inputs["approaches"].set_index("approach_id")
        med = features.median
        vis = med[(med > 0) & med.notna()]
        rc = a["road_class"].reindex(vis.index)
        self.class_scale = vis.groupby(rc).median()
        self.all_scale = float(vis.median())
        self.road_class = a["road_class"]
        self.visible = list(vis.index)
        return self

    def borrowed_scale(self, approach_ids) -> np.ndarray:
        rc = self.road_class.reindex(np.asarray(approach_ids))
        return rc.map(self.class_scale).fillna(self.all_scale).to_numpy(float)

    def predict(self, inputs, features, rows, fold=None):
        z = self._predict_norm(inputs, features, rows)
        z = np.where(np.isfinite(z), z, self._global(rows))
        return pred_frame("B", rows, np.maximum(z, 0) * self.borrowed_scale(rows["approach_id"]),
                          fold=fold)

    # global normalised profile, used by every method as the last fallback
    def _global_profile(self):
        F = self.F
        prof = F.profile.drop(index=[x for x in F.profile.index.levels[0]
                                     if x not in self.visible], level=0, errors="ignore")
        norm = prof / F.median.reindex(prof.index.get_level_values(0)).to_numpy()
        return norm.groupby(level=["is_sunday", "slot"]).median()

    def _global(self, rows):
        g = self._global_profile()
        b = pd.to_datetime(rows["bin"])
        key = pd.MultiIndex.from_arrays([(b.dt.day_of_week == 6).to_numpy(),
                                         ((b.dt.hour - 6) * 4 + b.dt.minute // 15).to_numpy()])
        return g.reindex(key).to_numpy(float)

    def params(self):
        return {"class_scale": self.class_scale.to_numpy(), "all_scale": self.all_scale,
                "profile": self.F.profile.to_numpy()}


class GlobalProfile(_TaskB):
    """Median normalised profile (is_sunday x bin) of the visible approaches x borrowed scale."""
    name = "global_profile"

    def _predict_norm(self, inputs, F, rows):
        return self._global(rows)


class IDWNewSite(_TaskB):
    """IDW of visible approaches' normalised counts at the same bin x borrowed scale."""
    name = "idw"

    def __init__(self, power: float = 2.0, d0_km: float = 0.25):
        self.power, self.d0 = power, d0_km

    def _predict_norm(self, inputs, F, rows):
        return idw_predict(inputs, F, rows, self.power, self.d0, target_scale=1.0,
                           fallback_y=np.full(len(rows), np.nan))


class CorridorNeighbour(_TaskB):
    """Nearest visible approach on the same road_name with heading within `max_angle` degrees
    that is observed in the bin; its normalised count x borrowed scale. IDW otherwise."""
    name = "corridor"

    def __init__(self, max_angle: float = 45.0, idw_power: float = 2.0):
        self.max_angle, self.idw_power = max_angle, idw_power

    def _predict_norm(self, inputs, F, rows):
        W = Wide(inputs["counts"])
        s = F.scale(W.ids)
        Z = W.X / np.where(s > 0, s, np.nan)[:, None]
        xy = site_xy(inputs["approaches"]).reindex(W.ids)
        D = distance_km(xy).to_numpy()
        ai, bi = W.idx(rows)
        y = np.full(len(rows), np.nan)
        for a in np.unique(ai):
            dh = np.abs((xy["heading_deg"].to_numpy() - xy["heading_deg"].iloc[a] + 180) % 360 - 180)
            cand = np.flatnonzero((xy["road_name"].to_numpy() == xy["road_name"].iloc[a])
                                  & (dh <= self.max_angle) & (np.arange(len(W.ids)) != a)
                                  & np.isfinite(s) & (s > 0))
            if not len(cand):
                continue
            cand = cand[np.argsort(D[a, cand])]
            sel = np.flatnonzero(ai == a)
            vals = Z[np.ix_(cand, bi[sel])]          # nearest first
            first = np.argmax(np.isfinite(vals), axis=0)
            v = vals[first, np.arange(len(sel))]
            y[sel] = v
        idw = idw_predict(inputs, F, rows, self.idw_power, 0.25, target_scale=1.0,
                          fallback_y=np.full(len(rows), np.nan))
        return np.where(np.isfinite(y), y, idw)


class GPKriging(_TaskB):
    """Per-bin GP on normalised counts over (x_km, y_km, heading sin, cos):
    Constant x Matern(nu=1.5, one length scale per input) + White. One hyperparameter set,
    fitted by maximising the summed log marginal likelihood over `n_fit_bins` training bins
    (each bin centred on its mean). Prediction: per bin, the bin mean + GP posterior mean."""
    name = "gp_kriging"

    def __init__(self, n_fit_bins: int = 400, seed: int = 0, nu: float = 1.5):
        self.n_fit_bins, self.seed, self.nu = n_fit_bins, seed, nu

    def _X(self, inputs, ids):
        xy = site_xy(inputs["approaches"]).reindex(ids)
        return xy[["x_km", "y_km", "hs", "hc"]].to_numpy(float)

    def fit(self, inputs, features, train_period="train"):
        super().fit(inputs, features, train_period)
        t0 = time.time()
        lo, hi = _period(train_period)
        W = Wide(inputs["counts"])
        s = features.scale(W.ids)
        Z = W.X / np.where(s > 0, s, np.nan)[:, None]
        X = self._X(inputs, W.ids)
        tr = np.flatnonzero((W.bins >= lo) & (W.bins < hi) & (np.isfinite(Z).sum(0) >= 6))
        rng = np.random.default_rng(self.seed)
        pick = rng.choice(tr, size=min(self.n_fit_bins, len(tr)), replace=False)
        kernel = (ConstantKernel(0.3, (1e-3, 1e2))
                  * Matern(length_scale=[3.0, 3.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e3), nu=self.nu)
                  + WhiteKernel(0.1, (1e-4, 1e1)))
        gps = []
        for b in pick:
            o = np.isfinite(Z[:, b])
            y = Z[o, b] - Z[o, b].mean()
            gps.append(GaussianProcessRegressor(kernel, optimizer=None).fit(X[o], y))

        def nll(theta):
            v, g = 0.0, np.zeros_like(theta)
            for gp in gps:
                lml, grad = gp.log_marginal_likelihood(theta, eval_gradient=True)
                v -= lml
                g -= grad
            return v, g

        res = minimize(nll, kernel.theta, jac=True, method="L-BFGS-B", bounds=kernel.bounds)
        self.kernel = kernel.clone_with_theta(res.x)
        self.theta = res.x
        self.fit_seconds = time.time() - t0
        return self

    def params(self):
        return {**super().params(), "theta": self.theta}

    def _predict_norm(self, inputs, F, rows):
        W = Wide(inputs["counts"])
        s = F.scale(W.ids)
        Z = W.X / np.where(s > 0, s, np.nan)[:, None]
        X = self._X(inputs, W.ids)
        ai, bi = W.idx(rows)
        y = np.full(len(rows), np.nan)
        for b in np.unique(bi):
            o = np.isfinite(Z[:, b])
            if o.sum() < 2:
                continue
            sel = np.flatnonzero(bi == b)
            mu = Z[o, b].mean()
            gp = GaussianProcessRegressor(self.kernel, optimizer=None).fit(X[o], Z[o, b] - mu)
            y[sel] = mu + gp.predict(X[ai[sel]])
        return y


TASK_B = [GlobalProfile, IDWNewSite, CorridorNeighbour, GPKriging]
