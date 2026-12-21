"""Generic training loop for learned models.

    hist = train(models, val_error=runner.val_error, max_epochs=50, patience=5)   # tuning
    train(models, epochs=hist.best_epoch)                                         # final refit

`models` are prepared LearnedModel replicas (one per seed for Task A, per fold for Task B); they
are trained in lockstep, one epoch each, so early stopping uses the validation error summed over
all of them (the pooled-validation rule). AdamW, gradient clipping, the loss and the batch size
come from each model's TrainConfig.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0        # max gradient norm; 0 = off
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 5             # epochs without a better validation error before stopping
    loss: str = "wape"            # "wape" (counts, as scored; the default since it won on validation
    #                               for the Task C MLP and gwn_none), or "huber" / "mse" on the
    #                               normalised deviation; observed target bins only (masked_loss)
    huber_delta: float = 1.0
    threads: int = 1              # torch CPU threads (fixed, for exact reproducibility)
    max_minutes: float | None = None   # wall-clock limit of one validation-driven training (one
    #                               grid setting, all seeds); the best epoch so far is kept and
    #                               History.time_limited is set. Not applied to the final refit.

    @classmethod
    def split(cls, kw: dict) -> tuple["TrainConfig", dict]:
        """(TrainConfig from the keys it knows, remaining keys)."""
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in kw.items() if k in names}), \
            {k: v for k, v in kw.items() if k not in names}

    def to_dict(self) -> dict:
        return asdict(self)


def set_determinism(threads: int = 1) -> None:
    """Same seed -> same numbers on CPU."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, kind: str = "huber",
                delta: float = 1.0, scale: torch.Tensor | None = None,
                base: torch.Tensor | None = None) -> torch.Tensor:
    """Loss over the entries where mask is True (observed target bins only).

    huber / mse: mean over those entries, on the normalised deviation r.
    wape: the WAPE of the batch in vehicle counts, as scored:
        sum |r_hat - r| * s  /  sum (base + s * r)
    with s and base the target's own normalisation (same shape as target; Tasks A, C: the
    approach's training median and HA; Task B: the road-class level and global-profile base,
    computed without the target's site), so base + s * r is the true count."""
    m = mask.bool()
    if not m.any():
        return pred.sum() * 0.0
    p, t = pred[m], target[m]
    if kind == "wape":
        if scale is None or base is None:
            raise ValueError("loss 'wape' needs the targets' scale and base")
        s, b = scale[m], base[m]
        return torch.sum(torch.abs(p - t) * s) / torch.clamp(torch.sum(b + s * t), min=1e-6)
    if kind == "mse":
        return torch.mean((p - t) ** 2)
    if kind == "huber":
        return torch.nn.functional.huber_loss(p, t, delta=delta)
    raise ValueError(kind)


def run_epoch(model) -> float:
    """One pass over the model's training batches; returns the mean batch loss."""
    cfg = model.train_cfg
    model.net.train()
    if getattr(model, "rng_state", None) is not None:   # own RNG stream (dropout) per replica
        torch.set_rng_state(model.rng_state)
    losses = []
    for batch in model.batches(model.epochs_trained):
        loss = model.batch_loss(batch)
        model.opt.zero_grad()
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.net.parameters(), cfg.grad_clip)
        model.opt.step()
        losses.append(float(loss.detach()))
    model.rng_state = torch.get_rng_state()
    model.epochs_trained += 1
    return float(np.mean(losses)) if losses else float("nan")


@dataclass
class History:
    epochs: list = field(default_factory=list)  # per epoch: train_loss, val_error, val_info, seconds
    best_epoch: int = 0                         # number of epochs at the best validation error
    best_val: float = float("inf")
    best_info: dict = field(default_factory=dict)
    stopped_early: bool = False
    time_limited: bool = False                  # stopped at TrainConfig.max_minutes

    def to_dict(self) -> dict:
        return asdict(self)


def train(models: list, val_error=None, epochs: int | None = None, max_epochs: int | None = None,
          patience: int | None = None, log=print) -> History:
    """Train `models` in lockstep.

    epochs given: exactly that many epochs, no validation (final refit).
    otherwise:    up to max_epochs, early stopping when the validation error (val_error(models)
                  -> (total, info)) has not improved for `patience` epochs. best_epoch records
                  the epoch count with the lowest total.
    """
    cfg = models[0].train_cfg
    n = epochs if epochs is not None else (max_epochs or cfg.max_epochs)
    patience = patience or cfg.patience
    h = History()
    start = time.time()
    for e in range(1, n + 1):
        t0 = time.time()
        loss = float(np.mean([run_epoch(m) for m in models]))
        rec = {"epoch": e, "train_loss": round(loss, 6)}
        if epochs is None and val_error is not None:
            v, info = val_error(models)
            rec.update(val_error=round(v, 4), val_info=info)
            if v < h.best_val * (1 - 1e-9):
                h.best_val, h.best_epoch, h.best_info = v, e, info
        rec["seconds"] = round(time.time() - t0, 2)
        h.epochs.append(rec)
        if log:
            log(f"    epoch {e:3d}  loss {loss:.4f}"
                + (f"  val {rec['val_error']:.1f} {rec.get('val_info', '')}" if "val_error" in rec else "")
                + f"  ({rec['seconds']:.1f}s)")
        if epochs is None and val_error is not None and e - h.best_epoch >= patience:
            h.stopped_early = True
            break
        if (epochs is None and cfg.max_minutes and e < n
                and time.time() - start > cfg.max_minutes * 60):
            h.time_limited = True
            if log:
                log(f"    stopped at the {cfg.max_minutes:g}-minute limit after epoch {e}")
            break
    if epochs is not None or val_error is None:
        h.best_epoch = n
    return h
