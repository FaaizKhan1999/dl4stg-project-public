"""Pooled GRU forecaster (Task C): a GRU over each approach's own 8-bin window; the last hidden
state goes to one head per horizon together with static and target-bin features
(src/models/seq.py)."""
from __future__ import annotations

from torch import nn

from src.models.registry import register
from src.models.seq import PooledForecaster


class GRUEncoder(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)

    def forward(self, x):                 # [B, W, n_in]
        out, _ = self.gru(x)
        return out[:, -1]                 # hidden state at the origin


@register("gru")
class GRUForecast(PooledForecaster):
    name = "gru"

    def encoder(self):
        return GRUEncoder(self.dims["n_seq"], self.hp["hidden"], self.hp["layers"], self.hp["dropout"])
