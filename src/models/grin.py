"""GRIN for Task A on the approach graph (Cini et al. 2022, compact re-implementation).

One sample = one whole DAY: [52 bins, N = 22 approaches]. Training loop, synthetic masks, loss
and prediction: dayfill.DayGapFill (shared with the U-Nets).
Inputs per approach and bin: deviation x (0 where hidden or not observed), visible mask m, and
the features of the other node models (data.CHANNELS): time of day, Sunday, minutes to sunset /
since sunrise, dark, low light, cameras in service, camera set changed, road class, night class,
lanes + missing flag, heading; plus day of week sin / cos.

Bidirectional graph recurrent imputation: one GRIL layer runs forwards through the day and one
backwards (each from a zero state at its end of the day, so nothing crosses days). At step t,
from the state h_{t-1}:
    first stage    x1_hat = Linear(h)                   x1 = m x + (1 - m) x1_hat
    spatial dec.   rep = ReLU(GC_1([x1, m, h]))         graph convolution (order 1) over the
                   x2_hat = Linear([rep, h])            current step's estimates and observed
                                                        values; x2 = m x + (1 - m) x2_hat
    graph GRU      h_t = GGRU([x2, m, features_t], h)   gates and candidate are diffusion graph
                                                        convolutions of order K (1 or 2)
Output per approach and bin: an MLP on [rep, h] of both directions, m and the features -> the
deviation. Loss (WAPE): the output plus 0.25 x each of the four stage estimates (x1_hat, x2_hat in
both directions), on hidden, observed bins of target approaches.

Graph convolution: GC_K(z) = W_0 z + sum over supports A and k = 1..K of W_{A,k} A^k z.
    grin_none        no supports: W_0 z only (identity adjacency; nothing is shared between
                     approaches: a bidirectional per-approach RNN with shared weights)
    grin_movements   forward and backward transition matrices of the training-period movements
                     (gwnet.transition_matrices, as Graph WaveNet)
    grin_adj_corr    (external validation) grin_none_corr's setting on the dataset's
                     shortest-road-distance kernel graph (gwnet.kernel_transition_matrices,
                     inputs["adjacency_paths"], the primary graph of chunk 12)
    grin_corr        grin_movements with linear interpolation's and the hybrid baseline's fills
                     (data.day_fills, visible bins only, recomputed for every synthetic mask) as
                     two input features; the output is a correction added to the hybrid's fill
                     (target: true - hybrid deviation; the head starts at 0)
    grin_none_corr   the same correction set-up on grin_none (identity adjacency)
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.baselines.common import BINS_PER_DAY
from src.models import data as D
from src.models.dayfill import DayGapFill
from src.models.gwnet import kernel_transition_matrices, transition_matrices
from src.models.registry import register

FEATURES = (tuple(c for c, _, _ in D.TIME_FEATURES) + tuple(c for c, _, _ in D.LIGHT_FEATURES)
            + tuple(c for c, _, _ in D.CAMERA_FEATURES) + D.C_STATIC)
FEAT = [D.CH[c] for c in FEATURES]
AUX_WEIGHT = 0.25


class DiffConv(nn.Module):
    """W_0 z + sum_{A, k} W_{A,k} A^k z over the node axis; z [b, N, c]."""

    def __init__(self, c_in, c_out, n_sup, order):
        super().__init__()
        self.order = order
        self.lin = nn.Linear(c_in * (1 + n_sup * order), c_out)

    def forward(self, z, sup):
        zs = [z]
        for A in sup:
            h = z
            for _ in range(self.order):
                h = torch.einsum("vw,bwc->bvc", A, h)      # node v gathers from its row of A
                zs.append(h)
        return self.lin(torch.cat(zs, -1))


class GGRUCell(nn.Module):
    def __init__(self, n_in, hidden, n_sup, order):
        super().__init__()
        self.zr = DiffConv(n_in + hidden, 2 * hidden, n_sup, order)
        self.c = DiffConv(n_in + hidden, hidden, n_sup, order)

    def forward(self, x, h, sup):
        z, r = torch.sigmoid(self.zr(torch.cat([x, h], -1), sup)).chunk(2, -1)
        c = torch.tanh(self.c(torch.cat([x, r * h], -1), sup))
        return z * h + (1 - z) * c


class GRIL(nn.Module):
    """One direction: returns per step (rep, h_{t-1}, x1_hat, x2_hat), stacked over time."""

    def __init__(self, n_feat, hidden, n_sup, order):
        super().__init__()
        self.hidden = hidden
        self.first = nn.Linear(hidden, 1)
        self.dec = DiffConv(2 + hidden, hidden, n_sup, 1)
        self.second = nn.Linear(2 * hidden, 1)
        self.cell = GGRUCell(2 + n_feat, hidden, n_sup, order)

    def forward(self, x, m, f, sup):                       # x, m [b, T, N]; f [b, T, N, F]
        b, T, N = x.shape
        h = x.new_zeros(b, N, self.hidden)
        reps, hs, x1s, x2s = [], [], [], []
        for t in range(T):
            xt, mt = x[:, t, :, None], m[:, t, :, None]
            x1_hat = self.first(h)
            x1 = mt * xt + (1 - mt) * x1_hat
            rep = torch.relu(self.dec(torch.cat([x1, mt, h], -1), sup))
            x2_hat = self.second(torch.cat([rep, h], -1))
            x2 = mt * xt + (1 - mt) * x2_hat
            reps.append(rep), hs.append(h), x1s.append(x1_hat[..., 0]), x2s.append(x2_hat[..., 0])
            h = self.cell(torch.cat([x2, mt, f[:, t]], -1), h, sup)
        return (torch.stack(reps, 1), torch.stack(hs, 1), torch.stack(x1s, 1), torch.stack(x2s, 1))


class GRINNet(nn.Module):
    def __init__(self, n_feat, hidden, n_sup, order, dropout, zero_head=False):
        super().__init__()
        self.fwd = GRIL(n_feat, hidden, n_sup, order)
        self.bwd = GRIL(n_feat, hidden, n_sup, order)
        self.out = nn.Sequential(nn.Linear(4 * hidden + 1 + n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)
        if zero_head:
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, m, f, sup):
        rf, hf, f1, f2 = self.fwd(x, m, f, sup)
        rb, hb, b1, b2 = (z.flip(1) for z in self.bwd(x.flip(1), m.flip(1), f.flip(1), sup))
        z = torch.cat([self.drop(torch.cat([rf, hf, rb, hb], -1)), m[..., None], f], -1)
        return self.out(z)[..., 0], (f1, f2, b1, b2)       # [b, T, N]


class GRINGapFill(DayGapFill):
    GRAPH = "movements"
    DEFAULTS = {"hidden": 32, "order": 1, "dropout": 0.0, "drop_approach": 0.1, "passes": 8}

    def build_dims(self, inputs, features, train_period, nt) -> dict:
        sup = []
        if self.GRAPH == "adj" and "adjacency" not in inputs:
            raise ValueError(f"{self.name} needs a dataset with a fixed sensor graph (inputs['adjacency'])")
        if self.GRAPH in ("movements", "adj") and "adjacency" in inputs:   # external validation:
            # the primary shortest-road-distance kernel (chunk 12), as gwn_adjsp
            sup = [A.tolist() for A in kernel_transition_matrices(inputs, nt.nodes, "adjacency_paths")]
        elif self.GRAPH == "movements":
            sup = [A.tolist() for A in transition_matrices(inputs, train_period, nt.nodes)]
        return {"n_feat": len(FEATURES) + 2 + (2 if self.FILLS else 0), "supports": sup}

    def build_net(self):
        h, dm = self.hp, self.dims
        return GRINNet(dm["n_feat"], h["hidden"], len(dm["supports"]), h["order"], h["dropout"],
                       zero_head=self.CORR)

    @property
    def supports(self) -> list:
        if getattr(self, "_sup", None) is None:
            self._sup = [torch.tensor(A, dtype=torch.float32) for A in self.dims["supports"]]
        return self._sup

    def make_inputs(self, nt, days, hide, fills) -> tuple:
        days = np.asarray(days)
        X = nt.days(nt.x)[days]                                     # [b, 52, N, C]
        vis = X[..., D.MASK] > 0
        if hide is not None:
            vis = vis & ~np.asarray(hide, bool).transpose(0, 2, 1)
        x = np.where(vis, X[..., D.DEV], 0.0) * (0.0 if self.zero_dev else 1.0)
        dow = nt.bins[days * BINS_PER_DAY].day_of_week.to_numpy() * 2 * np.pi / 7
        dw = np.broadcast_to(np.stack([np.sin(dow), np.cos(dow)], 1)[:, None, None, :],
                             (*X.shape[:3], 2))
        f = [X[..., FEAT], dw]
        if self.FILLS:                                              # interpolation, hybrid
            f += [np.clip(fl, -D.DEV_CLIP, D.DEV_CLIP).transpose(0, 2, 1)[..., None] for fl in fills]
        f = np.concatenate(f, -1)
        return tuple(torch.from_numpy(np.ascontiguousarray(a, np.float32)) for a in (x, vis, f))

    def forward(self, inputs) -> torch.Tensor:
        y, self._aux = self.net(*inputs, self.supports)
        return y.permute(0, 2, 1)                                   # [b, N, 52]

    def batch_loss(self, b):
        inp, y, m, s, base, add = b
        loss = self.loss(self.forward(inp) + add, y, m, s, base)
        for a in self._aux:                                         # stage estimates of the deviation
            loss = loss + AUX_WEIGHT * self.loss(a.permute(0, 2, 1), y, m, s, base)
        return loss


@register("grin_none")
class GRINNone(GRINGapFill):
    name, GRAPH = "grin_none", "none"


@register("grin_movements")
class GRINMovements(GRINGapFill):
    name, GRAPH = "grin_movements", "movements"


@register("grin_corr")
class GRINCorr(GRINGapFill):
    name, GRAPH, FILLS, CORR = "grin_corr", "movements", True, True


@register("grin_adj_corr")
class GRINAdjCorr(GRINGapFill):
    """grin_none_corr on the dataset's shortest-road-distance kernel graph (external validation)."""
    name, GRAPH, FILLS, CORR = "grin_adj_corr", "adj", True, True


@register("grin_none_corr")
class GRINNoneCorr(GRINGapFill):
    name, GRAPH, FILLS, CORR = "grin_none_corr", "none", True, True
