"""ConvLSTM v2 for Task C: shared weights over the heading slots, road features.

Fairness fixes to ConvLSTM v1 (src/models/convlstm.py), everything else the same (cropped 500 m
grid, 26 x 18 cells; 8-bin window; ConvLSTM, then a 1x1 conv head; loss only on observed targets
of target approaches):
  * Shared direction weights: the 4 heading slots (N, E, S, W) are a BATCH dimension, so one
    set of weights serves every direction, as in the pooled models. Slot k of a cell holds the
    planes of its own approach (0 + no_approach where none) and a nominal heading plane
    (sin / cos of 0, 90, 180, 270 deg) in place of v1's per-direction output weights. A slot
    sees its own approach only, so a 3x3 kernel mixes neighbouring cells within one heading.
  * Road features as per-slot input planes: road class one-hot, lanes + missing flag, night
    class (the static features of the pooled and graph models, without the heading).
Inputs from TaskCData.slot_inputs (data.py, G2_*):
    seq    [B, 4, W=8, 9, Hg, Wg]   own deviation, mask, low_light; cell-wide dark, calendar, sun
    static [B, 4, 17, Hg, Wg]       own same-day context, no_approach, road features; slot
                                    heading; occupied        (fed to every step and the head)
    target [B, 4, 36, Hg, Wg]       per horizon: own low_light and 1- / 7-day lags; cell-wide
                                    calendar, sun, dark, same-day flag              (head only)
Output [B, 4, H, Hg, Wg]; each approach reads its own (heading, row, col).

Variants: convlstm2_1x1 (1 x 1 kernels, no information between cells) and convlstm2_3x3.
For 1 x 1 kernels every cell and slot is computed on its own, so the model is evaluated only at
the 22 approach slots (`compact`): the same numbers as on the full grid (tested), ~85x less work.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models import data as D
from src.models.convlstm import ConvLSTM, ConvLSTMCell
from src.models.registry import register


class ConvLSTM2Net(nn.Module):
    def __init__(self, n_seq, n_static, n_target, hidden, layers, kernel, dropout, H):
        super().__init__()
        self.H = H
        self.cells = nn.ModuleList(ConvLSTMCell(n_seq + n_static if i == 0 else hidden, hidden, kernel)
                                   for i in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Conv2d(hidden + n_static + n_target, hidden, 1), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Conv2d(hidden, H, 1))

    def forward(self, seq, static, target):   # [B,S,W,C,Hg,Wg], [B,S,s,Hg,Wg], [B,S,t,Hg,Wg]
        B, S, W, C, Hg, Wg = seq.shape
        seq = seq.reshape(B * S, W, C, Hg, Wg)
        static = static.reshape(B * S, -1, Hg, Wg)
        target = target.reshape(B * S, -1, Hg, Wg)
        x = [torch.cat([seq[:, t], static], dim=1) for t in range(W)]
        for i, cell in enumerate(self.cells):
            h = seq.new_zeros(B * S, cell.hidden, Hg, Wg)
            c = torch.zeros_like(h)
            out = []
            for t in range(W):
                h, c = cell(x[t], (h, c))
                out.append(self.drop(h) if i < len(self.cells) - 1 else h)
            x = out
        z = torch.cat([self.drop(x[-1]), static, target], dim=1)
        return self.head(z).view(B, S, self.H, Hg, Wg)


class ConvLSTM2(ConvLSTM):
    KERNEL = 3
    DEFAULTS = {"hidden": 32, "layers": 1, "dropout": 0.0}

    def build_data(self, inputs, features, train_period, train_batch=None, **ctx):
        d = super().build_data(inputs, features, train_period, train_batch=train_batch, **ctx)
        H = len(d.horizons)
        self.dims.update({"n_seq": len(D.G2_SEQ_OWN) + len(D.G2_SEQ_CELL),
                          "n_static": len(D.G2_STATIC_OWN) + len(D.G2_STATIC_SLOT) + len(D.G2_STATIC_CELL),
                          "n_target": H * (len(D.G2_TARGET_OWN) + len(D.G2_TARGET_CELL)),
                          "version": 2})
        del self.dims["n_in"], self.dims["n_dirs"]
        return d

    @property
    def compact(self) -> bool:
        return self.dims["kernel"] == 1

    def build_net(self):
        h, dm = self.hp, self.dims
        return ConvLSTM2Net(dm["n_seq"], dm["n_static"], dm["n_target"], h["hidden"], h["layers"],
                            dm["kernel"], h["dropout"], dm["H"])

    def _inputs(self, d, o, compact=None):
        x = d.slot_inputs(o, self.grid)
        if self.compact if compact is None else compact:
            # 1x1 kernels: only the approach slots matter; lay them out as a 1 x N "grid"
            r, c, k = D.grid_positions(self.grid, d.nodes)
            x = [np.ascontiguousarray(np.moveaxis(a[:, k, ..., r, c], 0, -1)[:, None, ..., None, :])
                 for a in x]                                  # [b, 1, ..., 1, N]
        return [torch.from_numpy(a) for a in x]

    def to_nodes(self, out: torch.Tensor, nodes, compact=None) -> torch.Tensor:
        """[B, S, H, Hg, Wg] -> [B, N, H] at each approach's (heading, row, col)."""
        if self.compact if compact is None else compact:
            return out[:, 0, :, 0, :].permute(0, 2, 1)
        r, c, k = (torch.from_numpy(a) for a in D.grid_positions(self.grid, nodes))
        return out[:, k, :, r, c].permute(1, 0, 2)


@register("convlstm2_1x1")
class ConvLSTM2_1x1(ConvLSTM2):
    name, KERNEL = "convlstm2_1x1", 1


@register("convlstm2_3x3")
class ConvLSTM2_3x3(ConvLSTM2):
    name, KERNEL = "convlstm2_3x3", 3
