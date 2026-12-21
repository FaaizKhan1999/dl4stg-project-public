"""Model name -> class per task, so scripts can do `--model mlp --task A`.

    @register("mlp")
    class MLPGapFill(LearnedModel): task = "A" ...

    get("mlp", "A")   # -> MLPGapFill
"""
from __future__ import annotations

import importlib

MODELS: dict[str, dict[str, type]] = {}
# modules that register models; imported on first lookup
MODULES = ("src.models.mlp", "src.models.gru", "src.models.tcn", "src.models.gwnet", "src.models.convlstm", "src.models.convlstm2",
           "src.models.unet", "src.models.grin",
           "src.models.ignnk", "src.models.corr_c")


def register(name: str):
    def deco(cls):
        MODELS.setdefault(name, {})[cls.task] = cls
        return cls
    return deco


def _load():
    for m in MODULES:
        importlib.import_module(m)


def get(name: str, task: str) -> type:
    _load()
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    if task not in MODELS[name]:
        raise KeyError(f"model {name!r} has no Task {task} class (has {sorted(MODELS[name])})")
    return MODELS[name][task]


def names() -> list[str]:
    _load()
    return sorted(MODELS)
