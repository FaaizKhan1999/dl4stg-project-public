"""Base class for learned models: the baselines' fit / predict interface plus training hooks.

    m = Model(seed=0, hidden=64, lr=1e-3).fit(inputs, features, "train", epochs=12)
    pred = m.predict(inputs, features, rows, seed=0)      # Task A (fold=... for B)
    pred = m.predict(batch, features)                     # Task C
    m.save(path); m2 = Model.load(path)

A subclass sets `name`, `task`, `DEFAULTS` (its own hyperparameters) and implements
    build_data(inputs, features, train_period, **ctx) -> training data; sets self.dims
    build_net() -> torch.nn.Module (from self.hp and self.dims only)
    batches(epoch) -> iterable of training batches (use self.gen / data.training_rng)
    batch_loss(batch) -> scalar loss (use self.loss(pred, target, mask, scale, base); scale and
                         base of each target are needed for loss: wape)
    predict(...)  -> standard prediction frame (src.baselines.common.pred_frame)
Training-loop settings (lr, weight_decay, grad_clip, batch_size, max_epochs, patience, loss,
huber_delta, threads) go to TrainConfig; everything else must be in DEFAULTS.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from src.baselines.common import Baseline
from src.models.train import TrainConfig, masked_loss, set_determinism, train


class LearnedModel(Baseline):
    name = "learned"
    task = "?"
    DEFAULTS: dict = {}

    def __init__(self, seed: int = 0, **kw):
        self.train_cfg, hp = TrainConfig.split(kw)
        unknown = set(hp) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"{self.name}: unknown hyperparameters {sorted(unknown)}")
        self.hp = {**self.DEFAULTS, **hp}
        self.seed = int(seed)
        self.epochs_trained = 0
        self.dims: dict = {}
        self.net = None

    # ------------------------------------------------------------------ subclass hooks
    def build_data(self, inputs, features, train_period, **ctx):
        raise NotImplementedError

    def build_net(self) -> torch.nn.Module:
        raise NotImplementedError

    def batches(self, epoch: int):
        raise NotImplementedError

    def batch_loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    # ------------------------------------------------------------------ generic
    def loss(self, pred, target, mask, scale=None, base=None) -> torch.Tensor:
        """masked_loss with the configured kind; pass the targets' scale and base (same shape
        as target) so that loss: wape works (see masked_loss)."""
        return masked_loss(pred, target, mask, self.train_cfg.loss, self.train_cfg.huber_delta,
                           scale, base)

    def prepare(self, inputs, features, train_period="train", **ctx):
        """Build the training data, initialise the network (seeded) and the optimiser."""
        Baseline.fit(self, inputs, features, train_period)
        set_determinism(self.train_cfg.threads)
        self.train_period = train_period
        self.data = self.build_data(inputs, features, train_period, **ctx)
        self._init_net()
        return self

    def _init_net(self):
        torch.manual_seed(self.seed)
        self.net = self.build_net()
        self.rng_state = torch.get_rng_state()
        self.gen = torch.Generator().manual_seed(self.seed)
        c = self.train_cfg
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        self.epochs_trained = 0

    def fit(self, inputs, features, train_period="train", epochs: int | None = None, **ctx):
        """Same call as the baselines' fit; trains `epochs` (default max_epochs) epochs."""
        self.prepare(inputs, features, train_period, **ctx)
        self.history = train([self], epochs=epochs or self.train_cfg.max_epochs, log=None)
        return self

    def params(self) -> dict:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.net.state_dict().items()}

    def config(self) -> dict:
        return {"model": self.name, "task": self.task, "seed": self.seed, "hp": self.hp,
                "train": self.train_cfg.to_dict(), "dims": self.dims,
                "epochs_trained": self.epochs_trained}

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "config": self.config()}, path)
        path.with_suffix(".json").write_text(json.dumps(self.config(), indent=2, default=str))
        return path

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        c = ck["config"]
        m = cls(seed=c["seed"], **c["hp"], **c["train"])
        m.dims = c["dims"]
        m._init_net()
        m.net.load_state_dict(ck["state"])
        m.epochs_trained = c["epochs_trained"]
        return m

    def _eval(self, fn, *a):
        self.net.eval()
        with torch.no_grad():
            return fn(*a)
