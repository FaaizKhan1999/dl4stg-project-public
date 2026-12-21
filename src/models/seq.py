"""Pooled sequence forecasters for Task C (shared by gru.py and tcn.py).

Pooled: one network shared by all approaches, applied to each approach's OWN series only (no
information from other approaches; that is what the graph models add). Per case, from
TaskCData.case_inputs (the Task C inputs are defined once, in data.py):
    sequence  [W=8, 9]  deviation, mask, dark, low_light, calendar and light, per window bin
    static    [15]      road class, night class, lanes, heading + same-day context (mean
                        deviation 06:00..origin, share of bins observed, none-observed flag)
    target    [H=3, 12] calendar and light of each target bin, same-day flag, deviation 1 and
                        7 days earlier and their masks
    approach  optional embedding (emb_dim > 0): a learned per-approach offset
encoder(sequence) -> [hidden]; one head per horizon on [encoding, static, embedding, target_h].
Output: the normalised deviation at h = 1, 2, 4 bins; loss on observed targets only.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.baselines.common import pred_frame
from src.models import data as D
from src.models.base import LearnedModel

PREDICT_CHUNK = 8192


class Heads(nn.Module):
    def __init__(self, encoder: nn.Module, hidden: int, n_static: int, n_target: int, H: int,
                 n_nodes: int, emb_dim: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.emb = nn.Embedding(n_nodes, emb_dim) if emb_dim else None
        d = hidden + n_static + emb_dim + n_target
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            for _ in range(H))

    def forward(self, seq, static, target, node):
        z = [self.encoder(seq), static] + ([self.emb(node)] if self.emb is not None else [])
        z = torch.cat(z, dim=1)
        return torch.cat([h(torch.cat([z, target[:, i]], dim=1)) for i, h in enumerate(self.heads)],
                         dim=1)


class PooledForecaster(LearnedModel):
    task = "C"
    DEFAULTS = {"hidden": 32, "layers": 1, "dropout": 0.0, "emb_dim": 0}

    def encoder(self) -> nn.Module:
        """[batch, W, n_seq] -> [batch, hidden]."""
        raise NotImplementedError

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        if train_batch is None:
            raise ValueError("Task C needs train_batch=forecast_batches(data, period, include_target=True)")
        d = D.cached(D.task_c_data, train_batch, features)
        if len(d) and d.sample_bins().max() >= D._period(train_period)[1]:
            raise ValueError("training cases read bins after the training period")
        self.dims = {"n_seq": len(D.C_SEQ), "n_static": len(D.C_STATIC) + len(D.C_CONTEXT),
                     "n_target": D.N_TARGET, "H": len(d.horizons),
                     "n_nodes": int(d.dev.shape[2]), "W": int(d.dev.shape[1])}
        return d

    def build_net(self):
        h = self.hp
        return Heads(self.encoder(), h["hidden"], self.dims["n_static"], self.dims["n_target"],
                     self.dims["H"], self.dims["n_nodes"], h["emb_dim"], h["dropout"])

    @staticmethod
    def tensors(d: D.TaskCData, idx) -> tuple:
        seq, static, target = d.case_inputs(idx)
        return (torch.from_numpy(seq), torch.from_numpy(static), torch.from_numpy(target),
                torch.from_numpy(d.node[idx].astype(np.int64)))

    def batches(self, epoch):
        d = self.data
        for idx in torch.randperm(len(d), generator=self.gen).split(self.train_cfg.batch_size):
            i = idx.numpy()
            y = d.y[i]
            s, base = (torch.from_numpy(a) for a in d.case_norm(i))
            yield (*self.tensors(d, i), torch.from_numpy(np.nan_to_num(y).astype(np.float32)),
                   torch.from_numpy(np.isfinite(y)), s, base)

    def batch_loss(self, b):
        *x, y, m, s, base = b
        return self.loss(self.net(*x), y, m, s, base)

    def predict_deviation(self, d: D.TaskCData) -> np.ndarray:
        def run():
            out = [self.net(*self.tensors(d, i)).numpy()
                   for i in np.array_split(np.arange(len(d)), max(1, int(np.ceil(len(d) / PREDICT_CHUNK))))]
            return np.concatenate(out) if out else np.zeros((0, len(d.horizons)))
        return self._eval(run)

    def predict(self, batch, features, **_):
        d = D.cached(D.task_c_data, batch, features)
        r = self.predict_deviation(d)
        y = d.to_counts(r)[d.row_case, d.row_h]
        y = np.where(np.isfinite(y), y, d.base[d.row_case, d.row_h])
        rows = batch.origins.rename(columns={"target_bin": "bin"})
        out = pred_frame("C", rows, np.maximum(np.nan_to_num(y), 0))
        out["horizon"] = batch.origins["horizon"].to_numpy()
        return out
