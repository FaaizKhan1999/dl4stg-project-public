"""Masked U-Nets for Task A on the grid: masked image completion, one sample = one DAY.

Training loop, synthetic masks, loss and prediction: dayfill.DayGapFill (shared with GRIN).
Grid: the cropped 500 m grid (26 x 18 cells in the pilot, 9 occupied; src.grid.build, Grid.crop
as for the ConvLSTM); slot k of a cell = its approach with heading k (N, E, S, W).

v1 (unet_1x1, unet_3x3): the day's 52 bins folded into channels. Inputs from
data.day_grid_inputs (channels data.a_grid_channels):
    per slot (heading N / E / S / W of the cell) and bin   deviation (0 where hidden or not
                                                           observed), visible mask, low light
    per slot                                               heading sin / cos, road class, lanes +
                                                           missing flag, night class, approach
                                                           present; cameras in service (day mean)
    per bin, every cell                                    dark, minutes to sunset, time of day
    per day, every cell                                    day of week sin / cos, Sunday
Output: the deviation of every slot x bin ([B, 4 x 52, H, W]), read at each approach's (heading,
row, col) (data.grid_to_nodes) and turned into counts with base + s * r (HA and training median).
    unet_3x3   2-D U-Net: 2 down and 2 up levels (max-pool / transposed conv), widths c, 2c, 4c,
               two 3 x 3 convolutions per level, skip connections; the grid is zero-padded to a
               multiple of 4 (28 x 20) and the output cropped back
    unet_1x1   the same layers with 1 x 1 convolutions and no down / up-sampling: every cell is
               reconstructed from its own day alone (no information between cells)
With bins folded into channels, the first layer maps a cell's whole day (891 channels) to c
features and the 1 x 1 head writes all 4 x 52 outputs from c features: the test check with every
visible deviation zeroed barely changed WAPE (chunk 5).

v2, correction (unet2_corr_1x1, unet2_corr_3x3): v1 plus two input planes per slot x bin, the
hybrid baseline's and linear interpolation's fills (data.day_fills: from the visible bins of the
same approach and day only, recomputed for every synthetic training mask; clipped to +-DEV_CLIP
like the deviations). The output is a correction added to the hybrid's fill, so the target is
(true deviation - hybrid deviation) on hidden bins. The head starts at 0 (the model starts as
the hybrid).

3-D (unet3d_1, unet3d_3): time as an axis. Input [B, C, 52, H, W] with, per bin, the v1 inputs
of that bin (per slot: deviation, mask, low light, and the hybrid fill; per slot static and
cameras in service; dark, minutes to sunset, time of day; day of week, Sunday) = 4 x 4 + 4 x 16
+ 4 + 3 = 87 channels. A 1 x 1 x 1 stem (87 -> c), then a U-Net over time only: two 3 x k x k
convolutions per level, max-pool / transposed conv by 2 in time (52 -> 26 -> 13) with H, W kept,
widths c, 2c, 4c, skip connections; head 1 x 1 x 1 -> 4 slots. Predicts the full deviation (not
a correction). k = 1: no information between cells; every cell is computed on its own, so the
model is evaluated only at the occupied cells (`compact`, laid out as a 1 x n_cells grid: the same
numbers as on the full grid, tested).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from src.baselines.common import BINS_PER_DAY
from src.models import data as D
from src.models.convlstm import task_c_grid
from src.models.dayfill import DayGapFill
from src.models.registry import register

N_A_SLOT_BIN = len(D.A_SLOT_BIN)
N_A_SLOT_STATIC = len(D.A_SLOT_STATIC) + len(D.A_SLOT_DAY)
N_FILL = 2                                     # interpolation, hybrid (v2)


def block(n_in, n_out, k, dropout):
    return nn.Sequential(nn.Conv2d(n_in, n_out, k, padding=k // 2), nn.ReLU(),
                         nn.Conv2d(n_out, n_out, k, padding=k // 2), nn.ReLU(), nn.Dropout2d(dropout))


class UNet(nn.Module):
    """2 down / 2 up levels; spatial=False: 1 x 1 convolutions, no pooling or upsampling."""

    def __init__(self, n_in, n_out, base, dropout, spatial=True, zero_head=False):
        super().__init__()
        k = 3 if spatial else 1
        c1, c2, c3 = base, 2 * base, 4 * base
        self.spatial = spatial
        self.enc1, self.enc2 = block(n_in, c1, k, dropout), block(c1, c2, k, dropout)
        self.mid = block(c2, c3, k, dropout)
        if spatial:
            self.up2, self.up1 = nn.ConvTranspose2d(c3, c2, 2, stride=2), nn.ConvTranspose2d(c2, c1, 2, stride=2)
        else:
            self.up2, self.up1 = nn.Conv2d(c3, c2, 1), nn.Conv2d(c2, c1, 1)
        self.dec2, self.dec1 = block(2 * c2, c2, k, dropout), block(2 * c1, c1, k, dropout)
        self.head = nn.Conv2d(c1, n_out, 1)
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        H, W = x.shape[-2:]
        down = (lambda z: Fn.max_pool2d(z, 2)) if self.spatial else (lambda z: z)
        if self.spatial:
            x = Fn.pad(x, (0, (-W) % 4, 0, (-H) % 4))
        e1 = self.enc1(x)
        e2 = self.enc2(down(e1))
        m = self.mid(down(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)[..., :H, :W]


class GridDayModel(DayGapFill):
    """Day models on the cropped grid (shared by v1, v2 and the 3-D U-Net)."""

    def build_dims(self, inputs, features, train_period, nt) -> dict:
        g = task_c_grid(inputs, nt.nodes)
        return {"grid": {"H": g.H, "W": g.W, "index": g.index}}

    @property
    def grid(self):
        g = self.dims["grid"]
        return SimpleNamespace(H=g["H"], W=g["W"], index={k: tuple(v) for k, v in g["index"].items()})

    def grid_x(self, nt, days, hide) -> np.ndarray:
        """v1 inputs [b, 891, H, W]; deviation planes 0 under zero_dev."""
        x = D.day_grid_inputs(nt, days, self.grid, hide)
        if self.zero_dev:
            x[:, :D.N_HEAD_DIRS * BINS_PER_DAY] = 0            # dev planes come first (slot x bin)
        return x

    def fill_planes(self, fills, nt) -> np.ndarray:
        """[b, len(fills) x 4 x 52, H, W]: per fill, slot-major like the deviation planes."""
        return np.concatenate([D.nodes_to_grid(np.clip(f, -D.DEV_CLIP, D.DEV_CLIP), self.grid, nt.nodes)
                               for f in fills], axis=1)


class UNetGapFill(GridDayModel):
    SPATIAL = True
    DEFAULTS = {"base": 32, "dropout": 0.0, "drop_approach": 0.1, "passes": 8}

    def build_dims(self, inputs, features, train_period, nt) -> dict:
        n_in = len(D.a_grid_channels()) + (N_FILL * D.N_HEAD_DIRS * BINS_PER_DAY if self.FILLS else 0)
        return {**super().build_dims(inputs, features, train_period, nt),
                "n_in": n_in, "n_out": D.N_HEAD_DIRS * BINS_PER_DAY, "spatial": self.SPATIAL}

    def build_net(self):
        h, dm = self.hp, self.dims
        return UNet(dm["n_in"], dm["n_out"], h["base"], h["dropout"], dm["spatial"], zero_head=self.CORR)

    def make_inputs(self, nt, days, hide, fills) -> tuple:
        x = self.grid_x(nt, days, hide)
        if fills is not None:
            x = np.concatenate([x, self.fill_planes(fills, nt)], axis=1)
        return (torch.from_numpy(np.ascontiguousarray(x, np.float32)),)

    def forward(self, inputs) -> torch.Tensor:
        return D.grid_to_nodes(self.net(inputs[0]), self.grid, self.nodes)


@register("unet_1x1")
class UNet1x1(UNetGapFill):
    name, SPATIAL = "unet_1x1", False


@register("unet_3x3")
class UNet3x3(UNetGapFill):
    name, SPATIAL = "unet_3x3", True


@register("unet2_corr_1x1")
class UNet2Corr1x1(UNetGapFill):
    name, SPATIAL, FILLS, CORR = "unet2_corr_1x1", False, True, True


@register("unet2_corr_3x3")
class UNet2Corr3x3(UNetGapFill):
    name, SPATIAL, FILLS, CORR = "unet2_corr_3x3", True, True, True


# ------------------------------------------------------------------ 3-D U-Net (time as an axis)
def block3d(n_in, n_out, k, dropout):
    ks, pad = (3, k, k), (1, k // 2, k // 2)
    return nn.Sequential(nn.Conv3d(n_in, n_out, ks, padding=pad), nn.ReLU(),
                         nn.Conv3d(n_out, n_out, ks, padding=pad), nn.ReLU(), nn.Dropout3d(dropout))


class UNet3D(nn.Module):
    """Stem 1x1x1, then 2 down / 2 up levels in time only (52 -> 26 -> 13), kernels 3 x k x k."""

    def __init__(self, n_in, n_out, base, dropout, k):
        super().__init__()
        c1, c2, c3 = base, 2 * base, 4 * base
        self.stem = nn.Sequential(nn.Conv3d(n_in, c1, 1), nn.ReLU())
        self.enc1, self.enc2 = block3d(c1, c1, k, dropout), block3d(c1, c2, k, dropout)
        self.mid = block3d(c2, c3, k, dropout)
        self.up2 = nn.ConvTranspose3d(c3, c2, (2, 1, 1), stride=(2, 1, 1))
        self.up1 = nn.ConvTranspose3d(c2, c1, (2, 1, 1), stride=(2, 1, 1))
        self.dec2, self.dec1 = block3d(2 * c2, c2, k, dropout), block3d(2 * c1, c1, k, dropout)
        self.head = nn.Conv3d(c1, n_out, 1)

    def forward(self, x):                                   # [B, C, T, H, W]
        pool = lambda z: Fn.max_pool3d(z, (2, 1, 1))        # noqa: E731
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(pool(e1))
        m = self.mid(pool(e2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)                                # [B, 4, T, H, W]


def grid3d_channels() -> list[str]:
    """Channel names of UNet3DGapFill inputs (per bin)."""
    return ([f"{c}[{k}]" for c in D.A_SLOT_BIN + ("hybrid",) for k in range(D.N_HEAD_DIRS)]
            + [f"{c}[{k}]" for c in D.A_SLOT_STATIC + D.A_SLOT_DAY for k in range(D.N_HEAD_DIRS)]
            + list(D.A_BIN) + list(D.A_DAY))


class UNet3DGapFill(GridDayModel):
    K = 3
    FILLS = True                     # the hybrid fill is an input plane; the target is the full deviation
    DEFAULTS = {"base": 16, "dropout": 0.0, "drop_approach": 0.1, "passes": 8}

    def build_dims(self, inputs, features, train_period, nt) -> dict:
        d = super().build_dims(inputs, features, train_period, nt)
        r, c, _ = D.grid_positions(self.grid_from(d), nt.nodes)
        cells = sorted(set(zip(r.tolist(), c.tolist())))
        return {**d, "n_in": len(grid3d_channels()), "kernel": self.K, "cells": cells}

    @staticmethod
    def grid_from(d):
        g = d["grid"]
        return SimpleNamespace(H=g["H"], W=g["W"], index={k: tuple(v) for k, v in g["index"].items()})

    @property
    def compact(self) -> bool:
        return self.dims["kernel"] == 1

    def build_net(self):
        return UNet3D(self.dims["n_in"], D.N_HEAD_DIRS, self.hp["base"], self.hp["dropout"], self.dims["kernel"])

    def make_inputs(self, nt, days, hide, fills, compact=None) -> tuple:
        x = self.grid_x(nt, days, hide)                     # [b, 891, H, W] (v1 layout)
        b, (H, W), T, S_ = len(days), x.shape[-2:], BINS_PER_DAY, D.N_HEAD_DIRS
        n1, n2, n3 = N_A_SLOT_BIN * S_ * T, N_A_SLOT_STATIC * S_, len(D.A_BIN) * T
        sb = x[:, :n1].reshape(b, N_A_SLOT_BIN * S_, T, H, W)
        hyb = self.fill_planes(fills[1:], nt).reshape(b, S_, T, H, W)
        st = np.broadcast_to(x[:, n1:n1 + n2, None], (b, n2, T, H, W))
        cal = x[:, n1 + n2:n1 + n2 + n3].reshape(b, len(D.A_BIN), T, H, W)
        day = np.broadcast_to(x[:, n1 + n2 + n3:, None], (b, len(D.A_DAY), T, H, W))
        g = np.concatenate([sb, hyb, st, cal, day], axis=1)
        if self.compact if compact is None else compact:
            r, c = (np.array(v) for v in zip(*self.dims["cells"]))
            g = g[..., r, c][..., None, :]                  # [b, C, T, 1, n_cells]
        return (torch.from_numpy(np.ascontiguousarray(g, np.float32)),)

    def to_nodes(self, out, compact=None) -> torch.Tensor:
        """[b, 4, T, H, W] (or [b, 4, T, 1, n_cells]) -> [b, N, T]."""
        r, c, k = D.grid_positions(self.grid, self.nodes)
        if self.compact if compact is None else compact:
            cell = {rc: i for i, rc in enumerate(map(tuple, self.dims["cells"]))}
            ci = np.array([cell[(a, b_)] for a, b_ in zip(r.tolist(), c.tolist())])
            r, c = np.zeros_like(ci), ci
        r, c, k = (torch.from_numpy(np.asarray(a)) for a in (r, c, k))
        return out[:, k, :, r, c].permute(1, 0, 2)

    def forward(self, inputs) -> torch.Tensor:
        return self.to_nodes(self.net(inputs[0]))


@register("unet3d_1")
class UNet3D1(UNet3DGapFill):
    name, K = "unet3d_1", 1


@register("unet3d_3")
class UNet3D3(UNet3DGapFill):
    name, K = "unet3d_3", 3
