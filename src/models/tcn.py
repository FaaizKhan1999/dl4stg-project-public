"""Pooled TCN forecaster (Task C): causal dilated 1-D convolutions over each approach's own 8-bin
window. Kernel 2 with dilations 1, 2, 4 gives a receptive field of exactly 8 bins; each
residual block has two causal convolutions with the same dilation. `layers` repeats the
(1, 2, 4) stack. Same heads as the GRU (src/models/seq.py)."""
from __future__ import annotations

import torch.nn.functional as Fn
from torch import nn

from src.models.registry import register
from src.models.seq import PooledForecaster

DILATIONS = (1, 2, 4)
KERNEL = 2


class CausalConv(nn.Conv1d):
    def __init__(self, c_in, c_out, dilation):
        super().__init__(c_in, c_out, KERNEL, dilation=dilation)
        self.pad = (KERNEL - 1) * dilation

    def forward(self, x):                 # [B, C, W]; left padding only: no bin after t is used
        return super().forward(Fn.pad(x, (self.pad, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(CausalConv(c_in, c_out, dilation), nn.ReLU(), nn.Dropout(dropout),
                                 CausalConv(c_out, c_out, dilation), nn.ReLU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return Fn.relu(self.net(x) + self.skip(x))


class TCNEncoder(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        blocks, c = [], n_in
        for _ in range(layers):
            for dil in DILATIONS:
                blocks.append(ResidualBlock(c, hidden, dil, dropout))
                c = hidden
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):                 # [B, W, n_in]
        return self.blocks(x.transpose(1, 2))[:, :, -1]   # output at the origin


@register("tcn")
class TCNForecast(PooledForecaster):
    name = "tcn"

    def encoder(self):
        return TCNEncoder(self.dims["n_seq"], self.hp["hidden"], self.hp["layers"], self.hp["dropout"])
