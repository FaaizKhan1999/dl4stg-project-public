"""80 % prediction intervals (chunk 10): quantile heads on frozen final models, and a level interval.

Task C (tcn_corr) and Task A (grin_none_corr): each training seed's saved final-fit network is
loaded and FROZEN; its median (WAPE) head and predictions are unchanged. A new head per output
(TCN: one per horizon, on the same [encoding, static, target] input as the median head; GRIN: one
on the same [representation, mask, features] input as the output MLP) predicts the 10th and 90th
percentiles of the normalised deviation, trained with the pinball (quantile) loss on the training
period, with the same targets and the same additive part as the median head (TCN: the ridge_ar_l1
deviation; GRIN: the hybrid fill), for the model's own epoch count (Adam, lr 1e-3). Quantiles of
the deviation become quantiles of the count (count = HA + scale x deviation, scale > 0), clipped at
0 and ordered. The 3 training seeds' quantiles are averaged (the ensemble's interval). The heads
see only training-period data; the frozen network's training-period residuals are in-sample.

Task B (global profile): the level interval. In each fold, every visible target approach's level
is predicted as the road-class level would be without its own site (median training median of the
other sites' visible approaches of its road class; all-class median if none), and the 10th / 90th
percentiles of log(true training median / that level) give the interval
prediction x exp(q10) .. prediction x exp(q90) for the fold's held-out approaches.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import splits as S
from src.baselines.common import BINS_PER_DAY, pred_frame
from src.evaluate import find_run
from src.models import data as D
from src.models import registry

Q = (0.1, 0.9)


def pinball(q: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q [..., 2] (Q), y [...], mask [...] -> mean pinball loss over the masked entries."""
    tau = torch.tensor(Q, dtype=q.dtype)
    e = y[..., None] - q
    l = torch.maximum(tau * e, (tau - 1) * e)
    m = mask[..., None].to(q.dtype)
    return (l * m).sum() / m.sum().clamp(min=1)


class QHead(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


def load_frozen(task: str, name: str, seed: int, inputs, features, period: str = "train", **ctx):
    """The saved final-fit model of training seed `seed` (its run's weights), rebuilt on the
    training data, network frozen."""
    run = find_run(f"model_{task}_{name}")
    cfg = json.loads((run / "config.json").read_text())
    cls = registry.get(cfg["model"], task)
    m = cls(seed=seed, **cfg["hyperparameters"]).prepare(inputs, features, period, **ctx)
    ck = torch.load(run / "weights" / f"seed{seed}.pt", weights_only=False)
    m.net.load_state_dict(ck["state"])
    m.net.eval()
    for p in m.net.parameters():
        p.requires_grad_(False)
    return m, cfg


def _ordered(lo, hi):
    return np.minimum(lo, hi), np.maximum(lo, hi)


# ------------------------------------------------------------------ Task C: tcn_corr
def _tcn_z(m, d, idx):
    seq, static, target, node, R = m.tensors(d, idx)
    net = m.net
    z = [net.encoder(seq), static] + ([net.emb(node)] if net.emb is not None else [])
    z = torch.cat(z, 1)
    return [torch.cat([z, target[:, i]], 1) for i in range(target.shape[1])], R


def fit_tcn_quantiles(m, epochs: int, hidden: int = 32, batch: int = 256, seed: int = 0, log=None):
    d = m.data
    torch.manual_seed(seed)
    zs, _ = _tcn_z(m, d, np.arange(2))
    heads = nn.ModuleList(QHead(z.shape[1], hidden) for z in zs)
    opt = torch.optim.Adam(heads.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for e in range(epochs):
        tot = 0.0
        for idx in torch.randperm(len(d), generator=gen).split(batch):
            i = idx.numpy()
            with torch.no_grad():
                zs, R = _tcn_z(m, d, i)
            q = torch.stack([h(z) for h, z in zip(heads, zs)], 1) + R[..., None]      # [b, H, 2]
            y = d.y[i]
            loss = pinball(q, torch.from_numpy(np.nan_to_num(y).astype(np.float32)), torch.from_numpy(np.isfinite(y)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(i)
        if log:
            log(f"    quantile epoch {e + 1}: pinball {tot / len(d):.4f}")
    return heads


def predict_tcn_quantiles(m, heads, batch, features) -> pd.DataFrame:
    d = D.cached(D.task_c_data, batch, features)
    m.R_for(d, batch, features)
    with torch.no_grad():
        out = []
        for i in np.array_split(np.arange(len(d)), max(1, int(np.ceil(len(d) / 8192)))):
            zs, R = _tcn_z(m, d, i)
            out.append((torch.stack([h(z) for h, z in zip(heads, zs)], 1) + R[..., None]).numpy())
        q = np.concatenate(out)
    cols = []
    for k in range(2):
        y = d.to_counts(q[..., k])[d.row_case, d.row_h]
        cols.append(np.maximum(np.where(np.isfinite(y), y, d.base[d.row_case, d.row_h]), 0))
    lo, hi = _ordered(*cols)
    rows = batch.origins.rename(columns={"target_bin": "bin"})
    out = pred_frame("C", rows, lo)
    out["horizon"] = batch.origins["horizon"].to_numpy()
    return out.rename(columns={"y_hat": "q10"}).assign(q90=hi)


# ------------------------------------------------------------------ Task A: grin_none_corr
def _grin_z(m, inputs):
    x, msk, f = inputs
    net, sup = m.net, m.supports
    rf, hf, _, _ = net.fwd(x, msk, f, sup)
    rb, hb, _, _ = (z.flip(1) for z in net.bwd(x.flip(1), msk.flip(1), f.flip(1), sup))
    return torch.cat([torch.cat([rf, hf, rb, hb], -1), msk[..., None], f], -1)       # [b, T, N, dz]


def fit_grin_quantiles(m, epochs: int, hidden: int = 64, seed: int = 0, log=None):
    torch.manual_seed(seed)
    head, opt = None, None
    for e in range(epochs):
        tot = n = 0
        for b in m.batches(e):
            inp, y, mask, s, base, add = b
            with torch.no_grad():
                z = _grin_z(m, inp)
            if head is None:
                head = QHead(z.shape[-1], hidden)
                opt = torch.optim.Adam(head.parameters(), lr=1e-3)
            q = head(z).permute(0, 2, 1, 3) + add[..., None]                          # [b, N, 52, 2]
            loss = pinball(q, y, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            n += 1
        if log:
            log(f"    quantile epoch {e + 1}: pinball {tot / max(n, 1):.4f}")
    return head


def predict_grin_quantiles(m, head, inputs, features, rows, seed) -> pd.DataFrame:
    nt = D.cached(D.node_tensors, inputs, features, target_base="ha")
    t, n = nt.index(rows)
    day, slot = t // BINS_PER_DAY, t % BINS_PER_DAY
    days, inv = np.unique(day, return_inverse=True)
    out = []
    with torch.no_grad():
        for ch in np.array_split(days, max(1, int(np.ceil(len(days) / 16)))):
            inp, add = m.day_batch(nt, ch)
            out.append((head(_grin_z(m, inp)).permute(0, 2, 1, 3) + torch.from_numpy(add)[..., None]).numpy())
    R = np.concatenate(out)                                                            # [days, N, 52, 2]
    cols = []
    for k in range(2):
        y = nt.to_counts(R[inv.ravel(), n, slot, k], t, n)
        cols.append(np.maximum(np.nan_to_num(np.where(np.isfinite(y), y, nt.base[t, n])), 0))
    lo, hi = _ordered(*cols)
    return pred_frame("A", rows, lo, seed=seed).rename(columns={"y_hat": "q10"}).assign(q90=hi)


# ------------------------------------------------------------------ Task B: level interval
def loso_level_log_errors(inputs, features, targets) -> pd.Series:
    """log(true training median / road-class level without the approach's own site), for the
    visible target approaches of a fold."""
    a = inputs["approaches"].set_index("approach_id")
    med = features.median
    vis = med[(med > 0) & med.notna()]
    rc = a["road_class"].reindex(vis.index)
    site = a["site_id"].reindex(vis.index)
    out = {}
    for x in vis.index:
        if x not in targets:
            continue
        other = vis[site != site[x]]
        same = other[rc.reindex(other.index) == rc[x]]
        lev = same.median() if len(same) else other.median()
        out[x] = float(np.log(vis[x] / lev))
    return pd.Series(out)


# ------------------------------------------------------------------ conformal calibration (chunk 11)
ALPHA = 0.2


def cqr_scores(y, lo, hi) -> np.ndarray:
    """Conformalised-quantile-regression nonconformity: max(lo - y, y - hi) (negative inside)."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return np.maximum(lo - y, y - hi)


def conformal_quantile(scores, alpha: float = ALPHA) -> float:
    """The finite-sample split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score
    (+inf if n is too small)."""
    s = np.sort(np.asarray(scores, float)[np.isfinite(scores)])
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


def calibrate(cal: pd.DataFrame, test: pd.DataFrame, group: str, alpha: float = ALPHA):
    """Widen test intervals [q10, q90] by the conformal quantile of the calibration scores of their
    group (lower end clipped at 0). cal needs y, q10, q90, group; test q10, q90, group.
    -> (calibrated test frame, {group: correction})."""
    s = cal.assign(score=cqr_scores(cal["y"], cal["q10"], cal["q90"]))
    corr = {g: conformal_quantile(v["score"], alpha) for g, v in s.groupby(group)}
    missing = set(test[group]) - set(corr)
    if missing:
        raise ValueError(f"no calibration rows for {sorted(missing)}")
    c = test[group].map(corr).to_numpy(float)
    out = test.copy()
    out["q10"] = np.maximum(test["q10"].to_numpy(float) - c, 0)
    out["q90"] = np.maximum(test["q90"].to_numpy(float) + c, out["q10"])
    return out, corr
