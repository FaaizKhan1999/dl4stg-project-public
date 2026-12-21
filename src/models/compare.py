"""A model's row next to the best baseline, aggregated exactly as Table III.

    from src.models.compare import compare
    print(compare("C", {"gru": res}, also=["pooled_ridge_ar", "ha_decay"]).to_string())

Baselines come from results/tables/baselines_task*.csv; models are turned into the same tidy
table with src.evaluate.tidy (Task A: mean and std over the 3 seeds; B: pooled over folds,
held-out sites; C: pooled over horizons, plus per horizon; learned Task C models: per-seed mean
± std over the training seeds, see evaluate.mean_over_seeds). Use this for every report.
"""
from __future__ import annotations

import pandas as pd

from src import dataset as DS
from src.evaluate import tidy

TAB = DS.TABLES_DIR   # results/tables unless DL4STG_DATASET says otherwise
KEY = {"A": "WAPE", "B": "WAPE_norm", "C": "WAPE"}  # the metric "best" is chosen by
# (breakdown, level, metric, column label) shown per task
SHOW = {
    "A": [("overall", "all", "WAPE", "WAPE"), ("overall", "all", "WAPE_std", "± std (seeds)"),
          ("block", "short (<75 min)", "WAPE", "WAPE short"),
          ("block", "long (>=75 min)", "WAPE", "WAPE long"), ("overall", "all", "MAE", "MAE")],
    "B": [("overall", "all", "WAPE_norm", "WAPE_norm"),
          ("overall", "all", "WAPE_oracle_scale", "WAPE oracle-scale"),
          ("overall", "all", "MAE_norm", "MAE_norm")],
    "C": [("overall", "all", "WAPE", "WAPE pooled"), ("overall", "all", "WAPE_seed_std", "± std (seeds)"),
          ("horizon", "1", "WAPE", "WAPE 15 min"),
          ("horizon", "2", "WAPE", "WAPE 30 min"), ("horizon", "4", "WAPE", "WAPE 60 min"),
          ("overall", "all", "MAE", "MAE pooled")],
}


def _main_subset(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["level"] = t["level"].astype(str)
    return t[t["subset"].isin(["all", "held_out_site"])]


def baseline_table(task: str) -> pd.DataFrame:
    return _main_subset(pd.read_csv(TAB / f"baselines_task{task}.csv"))


def best_baseline(task: str, table: pd.DataFrame | None = None) -> str:
    t = baseline_table(task) if table is None else table
    o = t[t["breakdown"] == "overall"]
    return str(o.loc[o[KEY[task]].idxmin(), "baseline"])


def _rows(t: pd.DataFrame, task: str, names, kind: str) -> list[dict]:
    out = []
    for n in names:
        g = t[t["baseline"] == n]
        r = {"name": n, "kind": kind}
        for by, lvl, m, label in SHOW[task]:
            v = g[(g["breakdown"] == by) & (g["level"] == lvl)]
            r[label] = float(v[m].iloc[0]) if len(v) and m in v else float("nan")
        out.append(r)
    return out


def compare(task: str, models: dict, also=()) -> pd.DataFrame:
    """models: {name: score() result or an already tidy table}. Returns one row per model, the
    best baseline (by Table III's metric) and any baselines in `also`."""
    base = baseline_table(task)
    best = best_baseline(task, base)
    names = [best] + [a for a in also if a != best]
    rows = _rows(base, task, names, "baseline")
    rows[0]["kind"] = "best baseline"
    for n, r in models.items():
        t = r if isinstance(r, pd.DataFrame) else tidy(n, r, task)
        rows += _rows(_main_subset(t), task, [n], "model")
    return pd.DataFrame(rows).set_index("name")


def print_compare(task: str, models: dict, also=()) -> pd.DataFrame:
    df = compare(task, models, also)
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))
    return df
