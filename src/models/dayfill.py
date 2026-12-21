"""Task A models with one sample = one whole DAY (every approach at once): the shared training
loop of the U-Nets (unet.py) and GRIN (grin.py).

Training: training days only (whole days of the fit period: 28 for tuning, 35 for the final
fit). An epoch is `passes` passes over those days; every pass draws new hidden blocks
(data.synthetic_blocks, the outage-length distribution of the frozen masks: one block per
approach and day) and, with probability `drop_approach`, hides an approach's whole day. The loss
(WAPE by default) is on hidden, observed bins of target approaches only, never on a frozen
validation / test mask bin (data.task_a_data). The frozen masks are never used in training.

A subclass implements
    make_inputs(nt, days, hide, fills) -> tuple of tensors (hide [b, N, 52] or None; fills =
                                          (interp, hybrid) deviations [b, N, 52] if FILLS)
    forward(inputs) -> [b, N, 52] predicted deviation (or correction, CORR)
and sets
    FILLS   compute the hybrid / linear-interpolation fills (data.day_fills) from the visible
            bins of each day (recomputed for every synthetic mask)
    CORR    the output is a correction: prediction = hybrid fill + forward(...)

zero_dev (sanity check, never in training): every input computed from visible counts is set to
0 (deviations, the fill planes and, with CORR, the hybrid fill that the correction is added to);
masks and features stay. The model then sees a day with the right missingness but no counts.
"""
from __future__ import annotations

import numpy as np
import torch

from src.baselines.common import BINS_PER_DAY, pred_frame
from src import splits as S
from src.models import data as D
from src.models.base import LearnedModel

PREDICT_CHUNK = 16


class DayGapFill(LearnedModel):
    task = "A"
    FILLS = False
    CORR = False
    zero_dev = False

    # ------------------------------------------------------------------ subclass hooks
    def build_dims(self, inputs, features, train_period, nt) -> dict:
        """Model-specific entries of self.dims (shapes, grid, supports)."""
        return {}

    def make_inputs(self, nt, days, hide, fills) -> tuple:
        raise NotImplementedError

    def forward(self, inputs) -> torch.Tensor:
        raise NotImplementedError

    # ------------------------------------------------------------------ data
    def build_data(self, inputs, features, train_period, **ctx):
        nt = D.cached(D.node_tensors, inputs, features, target_base="ha")
        a = D.cached(D.task_a_data, nt, train_period)
        targets = set(S.load_targets())
        tmask = np.array([n in targets for n in nt.nodes])
        self.lengths = D.outage_lengths()
        self.dims = {"target_nodes": np.flatnonzero(tmask).tolist(),
                     **self.build_dims(inputs, features, train_period, nt)}
        if self.FILLS:
            self.dims["hybrid"] = D.hybrid_setup(inputs, features, train_period)
        # training days: whole days of the period on which a target approach may be a target
        ok = nt.days(a.target_ok)[..., tmask].any(1)              # [D, n_targets]
        days = np.unique(a.pairs[:, 0])
        self.train_days = days[ok[days].any(1)]
        return a

    def training_hide(self, epoch: int, rep: int = 0) -> np.ndarray:
        """[days, N, 52] bins hidden in pass `rep` of this epoch: one synthetic block per approach
        and day, plus whole approach-days with probability drop_approach. New every pass."""
        nt = self.data.nt
        n_days, N = len(self.train_days), len(nt.nodes)
        rng = D.training_rng(self.seed, epoch * 1000 + rep)
        hide = D.synthetic_blocks(n_days * N, self.lengths, rng).reshape(n_days, N, BINS_PER_DAY)
        drop = rng.random((n_days, N)) < self.hp["drop_approach"]
        return hide | drop[..., None]

    def loss_mask(self, hide: np.ndarray) -> np.ndarray:
        """[days, N, 52] training targets: hidden, observed (visible to the training data), not in
        any frozen mask, target approaches only."""
        a = self.data
        ok = a.nt.days(a.target_ok)[self.train_days].transpose(0, 2, 1)     # [days, N, 52]
        keep = np.zeros(len(a.nt.nodes), bool)
        keep[self.dims["target_nodes"]] = True
        return ok & hide & keep[None, :, None]

    def day_batch(self, nt, days, hide=None) -> tuple[tuple, np.ndarray]:
        """(model inputs, add [b, N, 52]): add = the hybrid fill for CORR models (else 0)."""
        fills = D.day_fills(nt, days, self.dims["hybrid"], hide) if self.FILLS else None
        if fills is not None and self.zero_dev:
            fills = tuple(np.zeros_like(f) for f in fills)
        self.nodes = list(nt.nodes)                       # read by forward (output -> approaches)
        inp = self.make_inputs(nt, days, hide, fills)
        add = fills[1] if self.CORR else np.zeros((len(days), len(nt.nodes), BINS_PER_DAY), np.float32)
        return inp, add

    def batches(self, epoch):
        """`passes` passes over the training days per epoch, each with new hidden bins."""
        nt = self.data.nt
        y = nt.days(nt.y)[self.train_days].transpose(0, 2, 1)               # [days, N, 52]
        base = nt.days(nt.base)[self.train_days].transpose(0, 2, 1)
        s = np.broadcast_to(nt.scale[None, :, None], y.shape)
        for rep in range(self.hp["passes"]):
            hide = self.training_hide(epoch, rep)
            m = self.loss_mask(hide)
            for idx in torch.randperm(len(self.train_days), generator=self.gen).split(self.train_cfg.batch_size):
                i = idx.numpy()
                inp, add = self.day_batch(nt, self.train_days[i], hide[i])
                yield (inp, torch.from_numpy(np.nan_to_num(y[i]).astype(np.float32)),
                       torch.from_numpy(m[i]), torch.from_numpy(np.nan_to_num(s[i]).astype(np.float32)),
                       torch.from_numpy(np.nan_to_num(base[i]).astype(np.float32)), torch.from_numpy(add))

    def batch_loss(self, b):
        inp, y, m, s, base, add = b
        return self.loss(self.forward(inp) + add, y, m, s, base)

    # ------------------------------------------------------------------ prediction
    def predict_days(self, nt, days) -> np.ndarray:
        """[len(days), N, 52] predicted deviations from the visible data of each whole day."""
        def run():
            out = []
            for ch in np.array_split(np.asarray(days), max(1, int(np.ceil(len(days) / PREDICT_CHUNK)))):
                inp, add = self.day_batch(nt, ch)
                out.append(self.forward(inp).numpy() + add)
            return np.concatenate(out)
        return self._eval(run)

    def predict(self, inputs, features, rows, seed=None):
        nt = D.cached(D.node_tensors, inputs, features, target_base="ha")
        t, n = nt.index(rows)
        day, slot = t // BINS_PER_DAY, t % BINS_PER_DAY
        days, inv = np.unique(day, return_inverse=True)
        R = self.predict_days(nt, days)
        y = nt.to_counts(R[inv.ravel(), n, slot], t, n)
        y = np.where(np.isfinite(y), y, nt.base[t, n])
        return pred_frame("A", rows, np.maximum(np.nan_to_num(y), 0), seed=seed)
