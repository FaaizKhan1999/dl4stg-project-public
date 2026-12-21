"""Dummy MLPs that exercise the learned-model pipeline end to end (accuracy is not the point).

    A: one approach-day (52 bins of deviation + mask + cameras in service, static features)
       -> the 52 deviations; trained on synthetic hidden blocks.
    B: every approach's deviation + mask at the bin (the target's whole site hidden) + the
       target's static and time features -> the target's deviation from the Task B base.
    C: the shared Task C inputs of the case (data.TaskCData.case_inputs), flattened -> 3 horizons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.baselines.common import BINS_PER_DAY, pred_frame
from src.models import data as D
from src.models.base import LearnedModel
from src.models.registry import register

POS = D.CH["positions_in_service"]


def mlp(n_in: int, hidden: int, n_out: int, layers: int = 1) -> nn.Module:
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, n_out))


def _t(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, np.float32))


# ------------------------------------------------------------------ Task A
@register("mlp")
class MLPGapFill(LearnedModel):
    name, task = "mlp", "A"
    DEFAULTS = {"hidden": 64, "layers": 1}

    def build_data(self, inputs, features, train_period, **ctx):
        nt = D.cached(D.node_tensors, inputs, features, target_base="ha")
        self.lengths = D.outage_lengths()
        self.dims = {"n_in": 5 * BINS_PER_DAY + len(D.STATIC) + 2, "n_out": BINS_PER_DAY}
        return D.task_a_data(nt, train_period)

    def build_net(self):
        return mlp(self.dims["n_in"], self.hp["hidden"], self.dims["n_out"], self.hp["layers"])

    @staticmethod
    def _x(nt, day, node, hide=None):
        X = nt.days(nt.x)[day, :, node]                   # [n, 52, C]
        dev, mask = X[..., D.DEV], X[..., D.MASK]
        if hide is not None:
            dev, mask = dev * ~hide, mask * ~hide
        first = X[:, 0]
        return np.concatenate([dev, mask, X[..., POS], X[..., D.CH["dark"]], X[..., D.CH["low_light"]],
                               first[:, D.STATIC],
                               first[:, [D.CH["is_sunday"], D.CH["min_to_sunset"]]]], axis=1)

    def batches(self, epoch):
        d = self.data
        P = d.pairs
        hide = D.synthetic_blocks(len(P), self.lengths, D.training_rng(self.seed, epoch))
        Y = d.nt.days(d.nt.y)[P[:, 0], :, P[:, 1]]
        ok = d.nt.days(d.target_ok)[P[:, 0], :, P[:, 1]] & hide
        x = self._x(d.nt, P[:, 0], P[:, 1], hide)
        base = d.nt.days(d.nt.base)[P[:, 0], :, P[:, 1]]
        scale = np.broadcast_to(d.nt.scale[P[:, 1]][:, None], base.shape)
        for idx in torch.randperm(len(P), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            yield (_t(x[i]), _t(np.nan_to_num(Y[i])), torch.as_tensor(ok[i]),
                   _t(np.nan_to_num(scale[i])), _t(np.nan_to_num(base[i])))

    def batch_loss(self, b):
        x, y, m, s, base = b
        return self.loss(self.net(x), y, m, s, base)

    def predict(self, inputs, features, rows, seed=None):
        nt = D.cached(D.node_tensors, inputs, features, target_base="ha")
        t, n = nt.index(rows)
        day, slot = t // BINS_PER_DAY, t % BINS_PER_DAY
        pairs, inv = np.unique(np.c_[day, n], axis=0, return_inverse=True)
        r = self._eval(lambda: self.net(_t(self._x(nt, pairs[:, 0], pairs[:, 1]))).numpy())
        y = nt.to_counts(r[inv.ravel(), slot], t, n)
        y = np.where(np.isfinite(y), y, nt.base[t, n])
        return pred_frame("A", rows, np.maximum(np.nan_to_num(y), 0), seed=seed)


# ------------------------------------------------------------------ Task B
@register("mlp")
class MLPNewSite(LearnedModel):
    name, task = "mlp", "B"
    DEFAULTS = {"hidden": 64, "layers": 1, "extra_sites": 0}

    def build_data(self, inputs, features, train_period, **ctx):
        nt = D.cached(D.node_tensors, inputs, features, target_base="global")
        d = D.cached(D.task_b_data, nt, train_period, inputs["approaches"])
        N = len(nt.nodes)
        self.dims = {"n_in": 2 * N + len(D.STATIC) + len(D.TIME) + len(D.LIGHT), "n_out": 1,
                     "n_nodes": N}
        return d

    def build_net(self):
        return mlp(self.dims["n_in"], self.hp["hidden"], 1, self.hp["layers"])

    @staticmethod
    def _x(nt, t, n, hide):
        """hide: [len(t), N] approaches made to look held out (the target's site at least)."""
        X = D.hide_nodes(nt.x[t], hide)                   # [n, N, C]
        k = np.arange(len(t))
        return np.concatenate([X[..., D.DEV], X[..., D.MASK], X[k, n][:, D.STATIC],
                               X[k, n][:, D.TIME + D.LIGHT]], axis=1)

    def batches(self, epoch):
        d = self.data
        P = d.pairs
        hide = d.site[None, :] == d.site[P[:, 1]][:, None]       # the target's whole site
        if self.hp["extra_sites"]:
            rng = D.training_rng(self.seed, epoch)
            for _ in range(self.hp["extra_sites"]):
                extra = rng.choice(d.visible_sites, len(P))
                hide |= d.site[None, :] == extra[:, None]
        y = d.y[P[:, 0], P[:, 1]]                                 # base without the own site
        base, scale = d.base[P[:, 0], P[:, 1]], d.scale[P[:, 1]]
        for idx in torch.randperm(len(P), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            yield (_t(self._x(d.nt, P[i, 0], P[i, 1], hide[i])), _t(y[i]),
                   torch.ones(len(i), dtype=torch.bool), _t(scale[i]), _t(base[i]))

    def batch_loss(self, b):
        x, y, m, s, base = b
        return self.loss(self.net(x)[:, 0], y, m, s, base)

    def predict(self, inputs, features, rows, fold=None):
        nt = D.cached(D.node_tensors, inputs, features, target_base="global")
        site = D.site_index(inputs["approaches"], nt.nodes)
        t, n = nt.index(rows)
        hide = site[None, :] == site[n][:, None]
        r = self._eval(lambda: self.net(_t(self._x(nt, t, n, hide))).numpy()[:, 0])
        y = nt.to_counts(r, t, n)
        y = np.where(np.isfinite(y), y, nt.base[t, n])
        return pred_frame("B", rows, np.maximum(np.nan_to_num(y), 0), fold=fold)


# ------------------------------------------------------------------ Task C
@register("mlp")
class MLPForecast(LearnedModel):
    name, task = "mlp", "C"
    DEFAULTS = {"hidden": 64, "layers": 1}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        if train_batch is None:
            raise ValueError("Task C needs train_batch=forecast_batches(data, period, include_target=True)")
        d = D.cached(D.task_c_data, train_batch, features)
        hi = D._period(train_period)[1]
        if len(d) and d.sample_bins().max() >= hi:
            raise ValueError("training cases read bins after the training period")
        W, H = d.dev.shape[1], len(d.horizons)
        self.dims = {"n_in": W * len(D.C_SEQ) + len(D.C_STATIC) + len(D.C_CONTEXT) + H * D.N_TARGET,
                     "n_out": H}
        return d

    def build_net(self):
        return mlp(self.dims["n_in"], self.hp["hidden"], self.dims["n_out"], self.hp["layers"])

    @staticmethod
    def _x(d, idx):
        return np.concatenate([a.reshape(len(idx), -1) for a in d.case_inputs(np.asarray(idx))], axis=1)

    def batches(self, epoch):
        d = self.data
        y = d.y
        for idx in torch.randperm(len(d), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            s, base = d.case_norm(i)
            yield (_t(self._x(d, i)), _t(np.nan_to_num(y[i])), torch.as_tensor(np.isfinite(y[i])),
                   _t(s), _t(base))

    def batch_loss(self, b):
        x, y, m, s, base = b
        return self.loss(self.net(x), y, m, s, base)

    def predict(self, batch, features, **_):
        d = D.cached(D.task_c_data, batch, features)
        r = self._eval(lambda: self.net(_t(self._x(d, np.arange(len(d))))).numpy())
        yc = d.to_counts(r)[d.row_case, d.row_h]
        base = d.base[d.row_case, d.row_h]
        y = np.where(np.isfinite(yc), yc, base)
        rows = batch.origins.rename(columns={"target_bin": "bin"})
        out = pred_frame("C", rows, np.maximum(np.nan_to_num(y), 0))
        out["horizon"] = batch.origins["horizon"].to_numpy()
        return out
