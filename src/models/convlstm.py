"""ConvLSTM for Task C on the 500 m grid (Shi et al. 2015), small, with a spatial ablation.

Grid: src.grid.build.build_grid (500 m cells, heading channels N/E/S/W), cropped to the bounding
box of the occupied cells plus 1 cell (Grid.crop): 26 x 18 cells in the pilot, 9 occupied, one
approach per (cell, heading). Inputs per origin bin from TaskCData.grid_inputs (the shared
Task C inputs, data.py: G_*):
    seq    [B, W=8, 23, Hg, Wg]  per heading: deviation, observed mask, low_light; cell-wide:
                                 dark, calendar and sun; no_approach (per heading) and occupied
    static [B, 17, Hg, Wg]       per heading: same-day context (mean deviation, share observed,
                                 none-observed flag) and no_approach; occupied
    target [B, 81, Hg, Wg]       per horizon: per heading low_light and the 1- / 7-day lags of
                                 the target bin; cell-wide calendar, sun, dark, same-day flag
Layers: `layers` ConvLSTM layers (hidden `hidden`, kernel k x k, zero padding) over the 8 window
bins -> last hidden state ++ static ++ target -> 1x1 conv, ReLU, dropout, 1x1 conv ->
[B, H x 4, Hg, Wg], i.e. 3 horizons x 4 headings per cell. Each approach reads its own
(row, col, heading) (data.grid_positions); the loss uses only observed targets of target
approaches.

Variants (identical but for the kernel size):
    convlstm_1x1   1 x 1 kernels: every cell on its own, no information between cells
    convlstm_3x3   3 x 3 kernels: neighbouring cells (500 m) mix at every step, so after the
                   8-bin window a cell sees up to 8 cells (4 km) away per layer
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from src import splits as S
from src.baselines.common import pred_frame
from src.models import data as D
from src.models.base import LearnedModel
from src.models.registry import register

PREDICT_CHUNK = 128
PAD = 1  # cells of padding around the occupied bounding box


def task_c_grid(inputs: dict, nodes) -> SimpleNamespace:
    """The cropped grid as plain data (H, W, index): approach positions and road geometry only,
    no counts."""
    from src.grid.build import build_grid
    g = build_grid({"approaches": inputs["approaches"], "road_segments": inputs["road_segments"]}).crop(PAD)
    D.grid_positions(g, nodes)     # raises if two approaches share a (cell, heading)
    return SimpleNamespace(H=g.H, W=g.W, index={n: tuple(int(v) for v in g.index[n]) for n in nodes})


class ConvLSTMCell(nn.Module):
    def __init__(self, n_in, hidden, k):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Conv2d(n_in + hidden, 4 * hidden, k, padding=k // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.conv(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    def __init__(self, n_in, n_static, n_target, hidden, layers, kernel, dropout, H, n_dirs):
        super().__init__()
        self.H, self.n_dirs = H, n_dirs
        self.cells = nn.ModuleList(ConvLSTMCell(n_in if i == 0 else hidden, hidden, kernel)
                                   for i in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Conv2d(hidden + n_static + n_target, hidden, 1), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Conv2d(hidden, H * n_dirs, 1))

    def forward(self, seq, static, target):        # [B,W,C,Hg,Wg], [B,s,Hg,Wg], [B,t,Hg,Wg]
        B, W, _, Hg, Wg = seq.shape
        x = seq.unbind(1)
        for i, cell in enumerate(self.cells):
            h = seq.new_zeros(B, cell.hidden, Hg, Wg)
            c = torch.zeros_like(h)
            out = []
            for t in range(W):
                h, c = cell(x[t], (h, c))
                out.append(self.drop(h) if i < len(self.cells) - 1 else h)
            x = out
        z = torch.cat([self.drop(x[-1]), static, target], dim=1)
        return self.head(z).view(B, self.H, self.n_dirs, Hg, Wg)    # [B, H, 4, Hg, Wg]


class ConvLSTM(LearnedModel):
    task = "C"
    KERNEL = 3
    DEFAULTS = {"hidden": 16, "layers": 1, "dropout": 0.1}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        if train_batch is None:
            raise ValueError("Task C needs train_batch=forecast_batches(data, period, include_target=True)")
        d = D.cached(D.task_c_data, train_batch, features)
        if len(d) and d.sample_bins().max() >= D._period(train_period)[1]:
            raise ValueError("training cases read bins after the training period")
        targets = set(S.load_targets())
        tmask = np.array([n in targets for n in d.nodes])
        g = task_c_grid(inputs, d.nodes)
        nd = D.N_HEAD_DIRS
        self.dims = {"n_in": nd * len(D.G_SEQ_DIR) + len(D.G_SEQ_CELL) + nd + 1,
                     "n_static": nd * len(D.G_STATIC_DIR) + len(D.G_STATIC_CELL),
                     "n_target": len(d.horizons) * (nd * len(D.G_TARGET_DIR) + len(D.G_TARGET_CELL)),
                     "H": len(d.horizons), "n_dirs": nd, "kernel": self.KERNEL,
                     "grid": {"H": g.H, "W": g.W, "index": g.index},
                     "target_nodes": np.flatnonzero(tmask).tolist()}
        self.train_origins = np.flatnonzero(np.isfinite(d.ob_y[:, tmask]).any((1, 2)))
        return d

    @property
    def grid(self) -> SimpleNamespace:
        g = self.dims["grid"]
        return SimpleNamespace(H=g["H"], W=g["W"], index={k: tuple(v) for k, v in g["index"].items()})

    def build_net(self):
        h, dm = self.hp, self.dims
        return ConvLSTMNet(dm["n_in"], dm["n_static"], dm["n_target"], h["hidden"], h["layers"],
                           dm["kernel"], h["dropout"], dm["H"], dm["n_dirs"])

    def to_nodes(self, out: torch.Tensor, nodes) -> torch.Tensor:
        """[B, H, 4, Hg, Wg] -> [B, N, H] at each approach's (row, col, heading)."""
        r, c, k = (torch.from_numpy(a) for a in D.grid_positions(self.grid, nodes))
        return out[:, :, k, r, c].permute(0, 2, 1)

    def _loss_mask(self, y):
        m = np.isfinite(y)
        keep = np.zeros(y.shape[1], bool)
        keep[self.dims["target_nodes"]] = True
        return m & keep[None, :, None]

    def _inputs(self, d, o):
        return [torch.from_numpy(a) for a in d.grid_inputs(o, self.grid)]

    def batches(self, epoch):
        d = self.data
        oi = self.train_origins
        for idx in torch.randperm(len(oi), generator=self.gen).split(self.train_cfg.batch_size):
            o = oi[idx.numpy()]
            y = d.ob_y[o]
            s, base = (torch.from_numpy(a) for a in d.origin_norm(o))
            yield (*self._inputs(d, o), torch.from_numpy(np.nan_to_num(y).astype(np.float32)),
                   torch.from_numpy(self._loss_mask(y)), s, base)

    def batch_loss(self, b):
        *x, y, m, s, base = b
        return self.loss(self.to_nodes(self.net(*x), self.data.nodes), y, m, s, base)

    def predict_origins(self, d: D.TaskCData) -> np.ndarray:
        """[B, N, H] deviations for every origin bin of d."""
        def run():
            out = []
            for o in np.array_split(np.arange(d.n_origins), max(1, int(np.ceil(d.n_origins / PREDICT_CHUNK)))):
                out.append(self.to_nodes(self.net(*self._inputs(d, o)), d.nodes).numpy())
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


@register("convlstm_1x1")
class ConvLSTM1x1(ConvLSTM):
    name, KERNEL = "convlstm_1x1", 1


@register("convlstm_3x3")
class ConvLSTM3x3(ConvLSTM):
    name, KERNEL = "convlstm_3x3", 3
