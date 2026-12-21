"""Graph WaveNet for Task C (Wu et al. 2019), small, with a graph ablation.

Input per origin bin: every approach at once, from TaskCData.origin_inputs (the shared Task C
inputs, data.py):
    seq [B, W=8, N=22, 9]   window: deviation, mask, dark, low_light, calendar and light
    static [B, N, 15]       road class, night class, lanes, heading + same-day context
    target [B, N, H=3, 12]  target-bin calendar / light, same-day flag, 1- and 7-day lags
Output [B, N, H]: the normalised deviation at h = 1, 2, 4 for every approach. The loss uses only
observed targets of target approaches; the other approaches are inputs only.

Layers: 1x1 start conv -> `blocks` x (dilations 1, 2, 4) gated causal convolutions
(tanh(filter) * sigmoid(gate), kernel 2, left padding only, so the receptive field is exactly
the 8-bin window) -> graph convolution with residual connection; skip connections from each
layer at the origin step are summed -> ReLU -> one head per horizon on [skip, static, target_h].

Graph convolution (diffusion, order K = 2):
    out = W_self x + sum over supports S and k = 1..K of W_{S,k} (S^k x)
Supports by variant:
    gwn_none       none: W_self x only (identity adjacency; no information between approaches)
    gwn_movements  forward and backward transition matrices of the approach graph from
                   training-period movements only (build_graph, share_of_from >= 0.05,
                   row-normalised)
    gwn_full       the same + adaptive adjacency softmax(ReLU(E1 E2^T)), node embeddings of size 8
    gwn_adjsp      (external validation, PRIMARY graph model) like gwn_movements, on the
                   dataset's shortest-road-distance kernel graph (inputs["adjacency_paths"], as in
                   DCRNN); on such a dataset gwn_full uses that graph + the adaptive part
    gwn_adj        (external validation, sensitivity) the same on the kernel of the listed
                   distance.csv edges only (inputs["adjacency"])
gwn_full has exactly gwn_movements' parameters plus E1, E2 and the adaptive terms' W_{adp,k}.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from src import splits as S
from src.models import data as D
from src.models.base import LearnedModel
from src.models.registry import register
from src.baselines.common import pred_frame

DILATIONS = (1, 2, 4)
MIN_SHARE = 0.05
PREDICT_CHUNK = 256


def kernel_transition_matrices(inputs: dict, nodes, key: str = "adjacency") -> tuple[np.ndarray, np.ndarray]:
    """Forward and backward transition matrices [N, N] of a fixed sensor graph
    (inputs["adjacency"]: from_approach, to_approach, weight; the external-validation datasets'
    Gaussian road-distance kernel), row-normalised. Static, so independent of the fit period."""
    adj = inputs[key]
    pos = {n: i for i, n in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)))
    for f, t, w in zip(adj["from_approach"], adj["to_approach"], adj["weight"]):
        if f in pos and t in pos and f != t:
            W[pos[f], pos[t]] = w

    def rownorm(M):
        r = M.sum(1, keepdims=True)
        return np.where(r > 0, M / np.where(r > 0, r, 1), 0.0)
    return rownorm(W), rownorm(W.T)


def transition_matrices(inputs: dict, train_period, nodes) -> tuple[np.ndarray, np.ndarray]:
    """Forward and backward transition matrices [N, N] of the approach graph, from the movements
    in `train_period` only (inputs["travel_times"] is already limited to the training period by
    model_inputs; it is cut again to `train_period`, e.g. train_tune when tuning). Rows sum to 1
    (0 for an approach without edges)."""
    from src.graph.build import build_graph
    data = {"approaches": inputs["approaches"], "travel_times_15min": inputs["travel_times"]}
    _, A, order = build_graph(data, train_period, kind="approach", min_share=MIN_SHARE)
    assert list(order) == list(nodes)

    def rownorm(M):
        r = M.sum(1, keepdims=True)
        return np.where(r > 0, M / np.where(r > 0, r, 1), 0.0)
    return rownorm(A), rownorm(A.T)


class GraphConv(nn.Module):
    def __init__(self, c: int, support_names: list[str], order: int, dropout: float):
        super().__init__()
        self.order = order
        self.terms = nn.ModuleDict({"self": nn.Conv2d(c, c, 1)})
        for n in support_names:
            for k in range(1, order + 1):
                self.terms[f"{n}_{k}"] = nn.Conv2d(c, c, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, supports: dict):          # x [B, C, N, T]
        out = self.terms["self"](x)
        for n, A in supports.items():
            h = x
            for k in range(1, self.order + 1):
                h = torch.einsum("vw,bcwt->bcvt", A, h)   # node v gathers from its row of A
                out = out + self.terms[f"{n}_{k}"](h)
        return self.drop(out)


class GatedLayer(nn.Module):
    def __init__(self, c: int, dilation: int, gconv: GraphConv):
        super().__init__()
        self.dil = dilation
        self.filt = nn.Conv2d(c, c, (1, 2), dilation=(1, dilation))
        self.gate = nn.Conv2d(c, c, (1, 2), dilation=(1, dilation))
        self.skip = nn.Conv2d(c, c, 1)
        self.gconv = gconv

    def forward(self, x, supports):
        xp = Fn.pad(x, (self.dil, 0))               # causal: left padding only
        h = torch.tanh(self.filt(xp)) * torch.sigmoid(self.gate(xp))
        s = self.skip(h[..., -1:])                  # skip at the origin step
        return self.gconv(h, supports) + x, s       # residual


class GWNet(nn.Module):
    def __init__(self, n_in, c, blocks, dropout, fixed: list[np.ndarray], adaptive: bool, n_nodes,
                 adp_dim, n_static, n_target, H, order=2):
        super().__init__()
        names = ["fwd", "bwd"][:len(fixed)] + (["adp"] if adaptive else [])
        for n, A in zip(names, fixed):
            self.register_buffer(f"A_{n}", torch.as_tensor(np.asarray(A), dtype=torch.float32))
        self.fixed_names = names[:len(fixed)]
        self.start = nn.Conv2d(n_in, c, 1)
        self.layers = nn.ModuleList(GatedLayer(c, d, GraphConv(c, names, order, dropout))
                                    for _ in range(blocks) for d in DILATIONS)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(c + n_static + n_target, c), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(c, 1)) for _ in range(H))
        self.adaptive = adaptive
        if adaptive:  # created last
            self.E1 = nn.Parameter(torch.randn(n_nodes, adp_dim) * 0.1)
            self.E2 = nn.Parameter(torch.randn(n_nodes, adp_dim) * 0.1)

    def supports(self) -> dict:
        sup = {n: getattr(self, f"A_{n}") for n in self.fixed_names}
        if self.adaptive:
            sup["adp"] = torch.softmax(torch.relu(self.E1 @ self.E2.T), dim=1)
        return sup

    def forward(self, seq, static, target):       # [B,W,N,k], [B,N,s], [B,N,H,t]
        x = self.start(seq.permute(0, 3, 2, 1))     # [B, C, N, W]
        sup = self.supports()
        skip = 0
        for layer in self.layers:
            x, s = layer(x, sup)
            skip = skip + s
        z = torch.relu(skip)[..., 0].permute(0, 2, 1)          # [B, N, C]
        z = torch.cat([z, static], dim=-1)
        return torch.cat([h(torch.cat([z, target[:, :, i]], dim=-1)) for i, h in enumerate(self.heads)],
                         dim=-1)                                # [B, N, H]


class GraphWaveNet(LearnedModel):
    task = "C"
    GRAPH = "full"            # none | movements | adj | adjsp | full
    DEFAULTS = {"channels": 16, "blocks": 1, "dropout": 0.1, "adp_dim": 8, "order": 2}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        if train_batch is None:
            raise ValueError("Task C needs train_batch=forecast_batches(data, period, include_target=True)")
        d = D.cached(D.task_c_data, train_batch, features)
        if len(d) and d.sample_bins().max() >= D._period(train_period)[1]:
            raise ValueError("training cases read bins after the training period")
        targets = set(S.load_targets())
        tmask = np.array([n in targets for n in d.nodes])
        if self.GRAPH in ("adj", "adjsp") and "adjacency" not in inputs:
            raise ValueError(f"gwn_{self.GRAPH} needs a dataset with a fixed sensor graph (inputs['adjacency'])")
        if self.GRAPH == "none":
            fixed = []
        elif "adjacency" in inputs:   # external validation: a road-distance kernel replaces movements
            # gwn_adjsp and gwn_full (primary, chunk 12): shortest-road-distance kernel (DCRNN);
            # gwn_adj (sensitivity): the kernel on the listed distance.csv edges only
            key = "adjacency" if self.GRAPH in ("adj", "movements") else "adjacency_paths"
            fixed = [m.tolist() for m in kernel_transition_matrices(inputs, d.nodes, key)]
        else:
            fixed = [m.tolist() for m in transition_matrices(inputs, train_period, d.nodes)]
        self.dims = {"n_in": len(D.C_SEQ), "n_static": len(D.C_STATIC) + len(D.C_CONTEXT),
                     "n_target": D.N_TARGET, "H": len(d.horizons), "n_nodes": len(d.nodes),
                     "target_nodes": np.flatnonzero(tmask).tolist(), "supports": fixed,
                     "graph": self.GRAPH}
        self.train_origins = np.flatnonzero(np.isfinite(d.ob_y[:, tmask]).any((1, 2)))
        return d

    def build_net(self):
        h, dm = self.hp, self.dims
        return GWNet(dm["n_in"], h["channels"], h["blocks"], h["dropout"],
                     [np.asarray(a) for a in dm["supports"]], self.GRAPH == "full", dm["n_nodes"],
                     h["adp_dim"], dm["n_static"], dm["n_target"], dm["H"], h["order"])

    def _loss_mask(self, y):
        m = np.isfinite(y)
        keep = np.zeros(y.shape[1], bool)
        keep[self.dims["target_nodes"]] = True
        return m & keep[None, :, None]

    def batches(self, epoch):
        d = self.data
        oi = self.train_origins
        for idx in torch.randperm(len(oi), generator=self.gen).split(self.train_cfg.batch_size):
            o = oi[idx.numpy()]
            seq, static, target = d.origin_inputs(o)
            y = d.ob_y[o]
            s, base = (torch.from_numpy(a) for a in d.origin_norm(o))
            yield (torch.from_numpy(seq), torch.from_numpy(static), torch.from_numpy(target),
                   torch.from_numpy(np.nan_to_num(y).astype(np.float32)),
                   torch.from_numpy(self._loss_mask(y)), s, base)

    def batch_loss(self, b):
        *x, y, m, s, base = b
        return self.loss(self.net(*x), y, m, s, base)

    def predict_origins(self, d: D.TaskCData) -> np.ndarray:
        """[B, N, H] deviations for every origin bin of d."""
        def run():
            out = []
            for o in np.array_split(np.arange(d.n_origins), max(1, int(np.ceil(d.n_origins / PREDICT_CHUNK)))):
                out.append(self.net(*(torch.from_numpy(a) for a in d.origin_inputs(o))).numpy())
            return np.concatenate(out)
        return self._eval(run)

    def predict(self, batch, features, **_):
        d = D.cached(D.task_c_data, batch, features)
        R = self.predict_origins(d)
        r = R[d.ob[d.row_case], d.node[d.row_case], d.row_h]
        y = d.base[d.row_case, d.row_h] + d.scale[d.row_case] * r
        y = np.where(np.isfinite(y), y, d.base[d.row_case, d.row_h])
        rows = batch.origins.rename(columns={"target_bin": "bin"})
        out = pred_frame("C", rows, np.maximum(np.nan_to_num(y), 0))
        out["horizon"] = batch.origins["horizon"].to_numpy()
        return out


@register("gwn_none")
class GWNNone(GraphWaveNet):
    name, GRAPH = "gwn_none", "none"


@register("gwn_none32")
class GWNNone32(GraphWaveNet):
    """gwn_none under its own run name, for the capacity check (chunk 12, PEMS08): no graph, run with
    gwn_full's setting (32 channels, dropout 0.1) so that gwn_full vs gwn_none32 isolates the graph."""
    name, GRAPH = "gwn_none32", "none"


@register("gwn_movements")
class GWNMovements(GraphWaveNet):
    name, GRAPH = "gwn_movements", "movements"


@register("gwn_adj")
class GWNAdj(GraphWaveNet):
    """gwn_movements' architecture on the kernel of the listed distance.csv edges (inputs["adjacency"];
    external validation, sensitivity)."""
    name, GRAPH = "gwn_adj", "adj"


@register("gwn_adjsp")
class GWNAdjSP(GraphWaveNet):
    """gwn_movements' architecture on the shortest-road-distance kernel graph (inputs["adjacency_paths"];
    the PRIMARY graph model of the external validation)."""
    name, GRAPH = "gwn_adjsp", "adjsp"


@register("gwn_full")
class GWNFull(GraphWaveNet):
    name, GRAPH = "gwn_full", "full"
