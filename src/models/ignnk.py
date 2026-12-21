"""IGNNK for Task B (new sites): inductive kriging with a diffusion graph convolution network
(after Wu et al., AAAI 2021), compact implementation.

One sample = one window of `window` bins of one day (24 bins with stride 12, the last window
ending at 19:00, or the whole day, 52 bins) over the PRESENT approaches:
    present = approaches with at least one visible count in the inputs (all 60 days), plus, at
              prediction, the approaches asked for (the fold's held-out site, 6808-NS). A fold's
              real held-out site has no visible count, so it is never present in training.
Inputs per approach (features of the node, as in IGNNK the window is the feature axis):
    normalised count (count / the approach's own training median; 0 where not visible) and the
    visible mask, per bin of the window
    window start slot sin / cos and Sunday (the same for every approach)
No static features (as in IGNNK; IGNNK models the SHAPE, the level comes from the base or from
src.models.level): with them the 11 training approaches' levels were memorised (validation
error rising fast after 3 epochs in a check on fold-wide tuning). Coordinates and headings
enter through the graph only. A held-out (or pseudo-new) approach therefore enters with zeros
and mask 0; no camera or light input of any approach is used.

Graph over the present approaches (adjacency(); only coordinates and headings, recomputed for
whichever approaches are present):
    ignnk_dist     A_ij = exp(-(d_ij / sigma)^2) * (2 + cos(heading_i - heading_j)) / 3, i != j,
                   sigma = std of the pairwise distances of the present approaches (IGNNK)
    ignnk_uniform  A_ij = 1, i != j (equal weight to every present approach): the ablation
P = D^-1 A (rows sum to 1; A is symmetric, so IGNNK's forward and backward transitions coincide).
Diffusion graph convolution of order K: X W_0 + sum_k P^k X W_k. Three layers as in IGNNK:
h1 = relu(DGC(x)), h2 = relu(DGC(h1)) + h1, out = DGC(h2) -> one value per bin of the window.

Output: the deviation r of every approach and bin from the Task B base (global profile x
road-class level, data.global_base), so the prediction is base + level * r (NodeTensors).

Training (the fit period only): every sample hides 1-3 random sites (all their approaches)
among the sites with visible data, as pseudo-new sites; a new draw every pass (`passes` passes
over the (day, window) samples per epoch). Loss (WAPE by default) on the hidden approaches'
visible bins, against the target built without the approach's own site (data.task_b_data).
Prediction: overlapping windows are averaged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.baselines.common import BINS_PER_DAY, pred_frame, site_xy
from src.models import data as D
from src.models.base import LearnedModel
from src.models.registry import register

NORM_CLIP = 10.0
WINDOW_TIME = ("slot_sin", "slot_cos", "is_sunday")
MAX_HIDDEN_SITES = 3


def window_starts(window: int) -> list[int]:
    """Starts of the windows that cover a day: stride window // 2, the last ending at 19:00."""
    if window >= BINS_PER_DAY:
        return [0]
    s = list(range(0, BINS_PER_DAY - window + 1, window // 2))
    if s[-1] + window < BINS_PER_DAY:
        s.append(BINS_PER_DAY - window)
    return s


def adjacency(static: pd.DataFrame, kind: str) -> np.ndarray:
    """[n, n] adjacency of the approaches in `static` (columns x_km, y_km, heading_deg ONLY, one
    row per present approach, in node order). Zero diagonal."""
    static = static[["x_km", "y_km", "heading_deg"]]
    n = len(static)
    if kind == "uniform":
        A = np.ones((n, n))
    elif kind == "dist":
        p = static[["x_km", "y_km"]].to_numpy(float)
        d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
        off = d[~np.eye(n, dtype=bool)]
        sigma = float(off.std()) if n > 1 and off.std() > 0 else 1.0
        h = np.radians(static["heading_deg"].to_numpy(float))
        A = np.exp(-(d / sigma) ** 2) * (2 + np.cos(h[:, None] - h[None])) / 3
    else:
        raise ValueError(kind)
    np.fill_diagonal(A, 0.0)
    return A


def transition(A: np.ndarray) -> np.ndarray:
    deg = A.sum(1, keepdims=True)
    return (A / np.where(deg > 0, deg, 1.0)).astype(np.float32)


class DGC(nn.Module):
    """Diffusion graph convolution: X W_0 + sum_{k=1..K} P^k X W_k; x [b, n, c], P [n, n]."""

    def __init__(self, c_in, c_out, order):
        super().__init__()
        self.order = order
        self.lin = nn.ModuleList([nn.Linear(c_in, c_out, bias=(k == 0)) for k in range(order + 1)])

    def forward(self, x, P):
        out, z = self.lin[0](x), x
        for k in range(1, self.order + 1):
            z = torch.matmul(P, z)
            out = out + self.lin[k](z)
        return out


class IGNNKNet(nn.Module):
    def __init__(self, n_feat, hidden, n_out, order, dropout):
        super().__init__()
        self.g1, self.g2 = DGC(n_feat, hidden, order), DGC(hidden, hidden, order)
        self.g3 = DGC(hidden, n_out, order)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, P):
        h1 = self.drop(torch.relu(self.g1(x, P)))
        h2 = self.drop(torch.relu(self.g2(h1, P))) + h1
        return self.g3(h2, P)


class IGNNK(LearnedModel):
    name, task = "ignnk", "B"
    KIND = "dist"
    DEFAULTS = {"window": 24, "hidden": 32, "order": 1, "dropout": 0.0, "passes": 1}

    # ------------------------------------------------------------------ graph and inputs
    @staticmethod
    def present(nt) -> np.ndarray:
        """Approaches with at least one visible count in the inputs (node indices)."""
        return np.flatnonzero(nt.x[..., D.MASK].any(0))

    def graph(self, inputs, node_ids) -> torch.Tensor:
        xy = site_xy(inputs["approaches"]).reindex(list(node_ids))
        return torch.from_numpy(transition(adjacency(xy, self.KIND)))

    @staticmethod
    def norm_counts(nt) -> np.ndarray:
        """[T, N] visible count / the approach's own training median (0 where not visible)."""
        s = nt.F.scale(nt.nodes)
        s = np.where(s > 0, s, np.nan)
        z = nt.to_counts(nt.y) / s[None, :]                 # nt.y is NaN where not visible
        return np.where(nt.x[..., D.MASK] > 0, np.clip(np.nan_to_num(z), 0, NORM_CLIP), 0.0)

    def make_x(self, nt, Z, t0: np.ndarray, nodes: np.ndarray, hide: np.ndarray | None) -> np.ndarray:
        """[b, n, F] node features of the windows starting at bins t0 ([b]) for `nodes` ([n]);
        hide [b, n]: approaches made to look held out (zeros, mask 0)."""
        W = self.hp["window"]
        t = t0[:, None] + np.arange(W)[None]                           # [b, W]
        z = Z[t][:, :, nodes]                                          # [b, W, n]
        m = nt.x[t][:, :, nodes, D.MASK]
        if hide is not None:
            z, m = z * ~hide[:, None, :], m * ~hide[:, None, :]
        tf = nt.x[t0][:, 0, [D.CH[c] for c in WINDOW_TIME]]           # [b, 3]
        b, n = len(t0), len(nodes)
        return np.concatenate([z.transpose(0, 2, 1), m.transpose(0, 2, 1),
                               np.broadcast_to(tf[:, None, :], (b, n, tf.shape[1]))], axis=2).astype(np.float32)

    # ------------------------------------------------------------------ training
    def build_data(self, inputs, features, train_period, **ctx):
        nt = D.cached(D.node_tensors, inputs, features, target_base="global")
        d = D.cached(D.task_b_data, nt, train_period, inputs["approaches"])
        self.dims = {"n_feat": 2 * self.hp["window"] + len(WINDOW_TIME),
                     "kind": self.KIND}
        self.nodes = self.present(nt)
        self.P = self.graph(inputs, [nt.nodes[i] for i in self.nodes])
        self.Z = self.norm_counts(nt)
        # samples: (day, window start) of the fit period with at least one target pair
        days = np.unique(d.pairs[:, 0] // BINS_PER_DAY)
        self.samples = np.array([dy * BINS_PER_DAY + s for dy in days for s in window_starts(self.hp["window"])])
        ok = np.zeros(nt.y.shape, bool)
        ok[d.pairs[:, 0], d.pairs[:, 1]] = True
        self.target_ok = ok
        sites = d.site[self.nodes]
        self.sites = sites
        self.site_choices = np.intersect1d(d.visible_sites, np.unique(sites))
        return d

    def build_net(self):
        h = self.hp
        return IGNNKNet(self.dims["n_feat"], h["hidden"], h["window"], h["order"], h["dropout"])

    def training_hide(self, epoch: int, rep: int) -> np.ndarray:
        """[samples, n_present] approaches hidden in pass `rep`: all approaches of 1-3 random
        sites per sample (a new draw every pass)."""
        rng = D.training_rng(self.seed, epoch * 1000 + rep)
        out = np.zeros((len(self.samples), len(self.nodes)), bool)
        for i in range(len(self.samples)):
            k = rng.integers(1, MAX_HIDDEN_SITES + 1)
            pick = rng.choice(self.site_choices, size=min(k, len(self.site_choices)), replace=False)
            out[i] = np.isin(self.sites, pick)
        return out

    def batches(self, epoch):
        d, W = self.data, self.hp["window"]
        nt = d.nt
        y, base, s = np.nan_to_num(d.y), np.nan_to_num(d.base), np.nan_to_num(d.scale)
        for rep in range(self.hp["passes"]):
            hide = self.training_hide(epoch, rep)
            for idx in torch.randperm(len(self.samples), generator=self.gen).split(self.train_cfg.batch_size):
                i = idx.numpy()
                t0 = self.samples[i]
                t = t0[:, None] + np.arange(W)[None]                           # [b, W]
                x = self.make_x(nt, self.Z, t0, self.nodes, hide[i])
                yy = y[t][:, :, self.nodes].transpose(0, 2, 1)                # [b, n, W]
                bb = base[t][:, :, self.nodes].transpose(0, 2, 1)
                ss = np.broadcast_to(s[self.nodes][None, :, None], yy.shape)
                m = self.target_ok[t][:, :, self.nodes].transpose(0, 2, 1) & hide[i][:, :, None]
                yield tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (x, yy)) + (
                    torch.from_numpy(m), torch.from_numpy(np.ascontiguousarray(ss, dtype=np.float32)),
                    torch.from_numpy(np.ascontiguousarray(bb, dtype=np.float32)))

    def batch_loss(self, b):
        x, y, m, s, base = b
        return self.loss(self.net(x, self.P), y, m, s, base)

    # ------------------------------------------------------------------ prediction
    def predict_norm(self, inputs, features, rows) -> tuple[np.ndarray, object]:
        """(r [len(rows)], nt): deviation from the Task B base for every row (approach, bin)."""
        nt = D.cached(D.node_tensors, inputs, features, target_base="global")
        t, n = nt.index(rows)
        nodes = np.union1d(self.present(nt), np.unique(n))
        P = self.graph(inputs, [nt.nodes[i] for i in nodes])
        Z = self.norm_counts(nt)
        W = self.hp["window"]
        days = np.unique(t // BINS_PER_DAY)
        t0 = np.array([dy * BINS_PER_DAY + s for dy in days for s in window_starts(W)])
        x = torch.from_numpy(self.make_x(nt, Z, t0, nodes, None))
        out = self._eval(lambda: self.net(x, P).numpy())                     # [b, n, W]
        acc = np.zeros((len(nt.bins), len(nodes)))
        cnt = np.zeros_like(acc)
        for j, s0 in enumerate(t0):
            acc[s0:s0 + W] += out[j].T
            cnt[s0:s0 + W] += 1
        R = acc / np.where(cnt > 0, cnt, np.nan)
        col = pd.Index(nodes).get_indexer(n)
        return R[t, col], nt

    def predict(self, inputs, features, rows, fold=None):
        r, nt = self.predict_norm(inputs, features, rows)
        t, n = nt.index(rows)
        y = nt.to_counts(r, t, n)
        y = np.where(np.isfinite(y), y, nt.base[t, n])
        return pred_frame("B", rows, np.maximum(np.nan_to_num(y), 0), fold=fold)


@register("ignnk_dist")
class IGNNKDist(IGNNK):
    name, KIND = "ignnk_dist", "dist"


@register("ignnk_uniform")
class IGNNKUniform(IGNNK):
    name, KIND = "ignnk_uniform", "uniform"
