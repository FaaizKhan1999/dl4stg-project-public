"""Task A baselines (gap filling): interpolation, historical average, seasonal naive,
day-scaled historical average, low-rank completion and IDW across sites.

All of them fill hidden bins from the masked inputs; fitted parameters come from the
training period only (profiles, the low-rank basis).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.baselines.common import (BINS_PER_DAY, Baseline, Wide, distance_km, fallback,
                                  ha_rows, pred_frame, site_xy)
from src.data.features import _period


class _TaskA(Baseline):
    task = "A"

    def predict(self, inputs, features, rows, seed=None):
        return pred_frame("A", rows, self._predict(inputs, features, rows), seed=seed)

    def params(self):
        return {"profile": self.F.profile.to_numpy(), "median": self.F.median.to_numpy()}


class HistoricalAverage(_TaskA):
    name = "hist_avg"

    def _predict(self, inputs, F, rows):
        return ha_rows(F, rows)


class LinearInterpolation(_TaskA):
    """Linear in time between the nearest observed bins of the same approach and day;
    historical average at the start/end of a day or across a whole-day gap."""
    name = "linear_interp"

    def _predict(self, inputs, F, rows):
        W = Wide(inputs["counts"])
        D = W.days()
        A, nd, B = D.shape
        obs = np.isfinite(D)
        pos = np.broadcast_to(np.arange(B), D.shape)
        prev = np.where(obs, pos, -1)
        prev = np.maximum.accumulate(prev, axis=2)
        nxt = np.where(obs, pos, B)
        nxt = np.minimum.accumulate(nxt[..., ::-1], axis=2)[..., ::-1]
        ai, bi = W.idx(rows)
        di, si = bi // B, bi % B
        p, n = prev[ai, di, si], nxt[ai, di, si]
        ok = (p >= 0) & (n < B)
        y = np.full(len(rows), np.nan)
        pv = D[ai[ok], di[ok], p[ok]]
        nv = D[ai[ok], di[ok], n[ok]]
        w = (si[ok] - p[ok]) / np.maximum(n[ok] - p[ok], 1)
        y[ok] = pv + w * (nv - pv)
        return fallback(y, ha_rows(F, rows))


class SeasonalNaive(_TaskA):
    """Same bin 7 days earlier if observed, else historical average."""
    name = "seasonal_naive"

    def _predict(self, inputs, F, rows):
        W = Wide(inputs["counts"])
        ai, bi = W.idx(rows)
        li = bi - 7 * BINS_PER_DAY
        y = np.full(len(rows), np.nan)
        ok = li >= 0
        y[ok] = W.X[ai[ok], li[ok]]
        return fallback(y, ha_rows(F, rows))


class DayScaledHA(_TaskA):
    """Profile x (observed counts that day / profile on the same bins); ratio 1 if the day
    has fewer than `min_obs` observed bins."""
    name = "day_scaled_ha"

    def __init__(self, min_obs: int = 4):
        self.min_obs = min_obs

    def _predict(self, inputs, F, rows):
        W = Wide(inputs["counts"])
        H = F.ha(np.repeat(W.ids, len(W.bins)), np.tile(W.bins, len(W.ids))).reshape(W.X.shape)
        D, Hd = W.days(), H.reshape(W.days().shape)
        obs = np.isfinite(D) & np.isfinite(Hd)
        num = np.where(obs, D, 0).sum(2)
        den = np.where(obs, Hd, 0).sum(2)
        ratio = np.where((obs.sum(2) >= self.min_obs) & (den > 0), num / np.where(den > 0, den, 1), 1.0)
        ai, bi = W.idx(rows)
        return ha_rows(F, rows) * ratio[ai, bi // BINS_PER_DAY]


class LowRank(_TaskA):
    """Soft-impute on the (approach x day) x bin matrix of normalised residuals
    (count / approach median - normalised historical average), training period only,
    truncated to `rank`; the bin basis V (rank x 52) is the fitted parameter.
    A day-row with hidden bins is filled by ridge-projecting its observed (non-hidden) residuals
    onto V, so with little information it shrinks to the historical average."""
    name = "low_rank"

    def __init__(self, rank: int = 3, shrink: float = 0.02, ridge: float = 1.0, iters: int = 300):
        self.rank, self.shrink, self.ridge, self.iters = rank, shrink, ridge, iters

    @staticmethod
    def _residuals(inputs, F):
        W = Wide(inputs["counts"])
        s = F.scale(W.ids)
        s = np.where(s > 0, s, np.nan)
        H = F.ha(np.repeat(W.ids, len(W.bins)), np.tile(W.bins, len(W.ids))).reshape(W.X.shape)
        R = (W.X - H) / s[:, None]
        return W, s, R.reshape(W.days().shape)

    def fit(self, inputs, features, train_period="train"):
        super().fit(inputs, features, train_period)
        lo, hi = _period(train_period)
        W, _, R = self._residuals(inputs, features)
        days = pd.DatetimeIndex(W.bins[::BINS_PER_DAY])
        tr = (days >= lo) & (days < hi)
        Z = R[:, tr, :].reshape(-1, BINS_PER_DAY)
        Z = Z[np.isfinite(Z).sum(1) >= 8]
        M = np.isfinite(Z)
        Zf = np.where(M, Z, 0.0)
        est = np.zeros_like(Zf)
        lam = self.shrink * np.linalg.svd(Zf, compute_uv=False)[0]
        Vt = None
        for _ in range(self.iters):
            U, sv, Vt = np.linalg.svd(np.where(M, Zf, est), full_matrices=False)
            sv = np.maximum(sv - lam, 0)[: self.rank]
            new = (U[:, : self.rank] * sv) @ Vt[: self.rank]
            done = np.linalg.norm(new - est) < 1e-5 * max(np.linalg.norm(est), 1)
            est = new
            if done:
                break
        self.V = Vt[: self.rank]
        return self

    def params(self):
        return {**super().params(), "V": self.V}

    def _predict(self, inputs, F, rows):
        W, s, R = self._residuals(inputs, F)
        ai, bi = W.idx(rows)
        di = bi // BINS_PER_DAY
        corr = np.zeros(len(rows))
        k = self.V.shape[0]
        for a, d in set(zip(ai.tolist(), di.tolist())):
            r = R[a, d]
            o = np.isfinite(r)
            if not o.any():
                continue
            Vo = self.V[:, o]
            u = np.linalg.solve(Vo @ Vo.T + self.ridge * np.eye(k), Vo @ r[o])
            sel = (ai == a) & (di == d)
            corr[sel] = (u @ self.V)[bi[sel] % BINS_PER_DAY] * s[a]
        y = ha_rows(F, rows) + np.nan_to_num(corr)
        return fallback(np.maximum(y, 0), ha_rows(F, rows))


class IDWSites(_TaskA):
    """Inverse-distance weighting of other approaches' normalised counts (count / median) at the
    same bin, denormalised with the target's own median. Distances are floored at `d0_km`
    (same-site approaches). Historical average when no other approach is observed."""
    name = "idw_sites"

    def __init__(self, power: float = 2.0, d0_km: float = 0.25):
        self.power, self.d0 = power, d0_km

    def _predict(self, inputs, F, rows):
        return idw_predict(inputs, F, rows, self.power, self.d0,
                           target_scale=F.scale(rows["approach_id"].to_numpy()),
                           fallback_y=ha_rows(F, rows))


def idw_predict(inputs, F, rows, power, d0, target_scale, fallback_y, exclude=()):
    W = Wide(inputs["counts"])
    s = F.scale(W.ids)
    Z = W.X / np.where(s > 0, s, np.nan)[:, None]
    if exclude:
        Z[np.isin(W.ids, list(exclude))] = np.nan
    D = distance_km(site_xy(inputs["approaches"])).reindex(index=W.ids, columns=W.ids).to_numpy()
    Wt = 1.0 / np.maximum(D, d0) ** power
    ai, bi = W.idx(rows)
    zc = Z[:, bi]                                    # (A, n)
    w = Wt[:, ai]                                    # (A, n)
    w = np.where(np.isfinite(zc), w, 0.0)
    w[ai, np.arange(len(ai))] = 0.0                  # never the target itself
    num = (w * np.nan_to_num(zc)).sum(0)
    den = w.sum(0)
    y = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan) * target_scale
    return fallback(y, fallback_y)


def visible_gap_minutes(inputs, rows) -> np.ndarray:
    """Length (min) of the run of unobserved bins, within the day, that contains each row,
    as the model sees it in its inputs (hidden + naturally missing bins)."""
    W = Wide(inputs["counts"])
    D = W.days()
    B = D.shape[2]
    miss = ~np.isfinite(D)
    pos = np.broadcast_to(np.arange(B), D.shape)
    start = np.maximum.accumulate(np.where(~miss, pos, -1), axis=2) + 1     # first missing bin of run
    end = np.minimum.accumulate(np.where(~miss, pos, B)[..., ::-1], axis=2)[..., ::-1]  # one past
    ai, bi = W.idx(rows)
    di, si = bi // B, bi % B
    return (end[ai, di, si] - start[ai, di, si]) * 15


class HybridInterpLowRank(_TaskA):
    """Linear interpolation inside gaps shorter than `long_min` (as visible in the inputs),
    low-rank completion for longer gaps."""
    name = "hybrid_interp_lowrank"

    def __init__(self, rank: int = 3, ridge: float = 0.1, long_min: int = 75):
        self.lr = LowRank(rank=rank, ridge=ridge)
        self.li = LinearInterpolation()
        self.long_min = long_min

    def fit(self, inputs, features, train_period="train"):
        super().fit(inputs, features, train_period)
        self.lr.fit(inputs, features, train_period)
        return self

    def params(self):
        return self.lr.params()

    def _predict(self, inputs, F, rows):
        long_ = visible_gap_minutes(inputs, rows) >= self.long_min
        return np.where(long_, self.lr._predict(inputs, F, rows), self.li._predict(inputs, F, rows))


TASK_A = [LinearInterpolation, HistoricalAverage, SeasonalNaive, DayScaledHA, LowRank,
          IDWSites, HybridInterpLowRank]
