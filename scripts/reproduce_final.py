"""Reproducibility check of the final models (chunk 11): re-run them and compare the test predictions
with the saved runs.

    python scripts/reproduce_final.py --part C      # tcn_corr (3 seeds) and its seed ensemble
    python scripts/reproduce_final.py --part A      # grin_none_corr (3 seeds), its ensemble, route_A
    python scripts/reproduce_final.py --part B      # ignnk_dist (3 seeds x 8 folds), its ensemble, global profile
    python scripts/reproduce_final.py --summarise   # -> results/tables/reproducibility.csv

Meant to be run in a CLEAN CHECKOUT of the commit under test, with the private data linked in and
the saved runs to compare against copied into its results/runs (config.json, predictions.parquet).
Each learned model is re-run from its recorded setting (the config's hyperparameters, as chosen by
the grid search; the grid itself is not repeated): the epoch count is re-selected by early stopping
on val1 + val2 with the models fitted on train_tune, then the models are refitted on train for that
many epochs and predict the test period (src.models.experiments.learned_refit, the same
select / final_fit path as scripts/train_model.py). route_A re-fits linear interpolation and routes
with tau = 120 min; the global profile (with the road-class level) is re-fitted per fold. Nothing is
saved as a run. Per part: results/reproduce/<part>.json (epochs, max |difference| per component,
rows compared, seconds); skipped if it exists.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.baselines.new_sites import GlobalProfile  # noqa: E402
from src.data.features import build_features  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, prediction_rows  # noqa: E402
from src.models import experiments as X  # noqa: E402

OUT = REPO_ROOT / "results" / "reproduce"
TAB = REPO_ROOT / "results" / "tables"


def compare(new: pd.DataFrame, run: str, key: list[str]) -> dict:
    """Max |difference| of y_hat against the saved run's predictions on the same keys."""
    path = find_run(run)
    ref = pd.read_parquet(path / "predictions.parquet")
    key = [k for k in key if k in ref.columns and k in new.columns]
    a = ref[key + ["y_hat"]].copy()
    b = new[key + ["y_hat"]].copy()
    for k in key:
        if k not in ("approach_id", "bin"):
            a[k], b[k] = a[k].astype("float64"), b[k].astype("float64")
    j = a.merge(b, on=key, how="outer", suffixes=("_saved", "_new"), indicator=True)
    both = j[j["_merge"] == "both"]
    diff = (both["y_hat_saved"] - both["y_hat_new"]).abs()
    return {"run": path.name, "rows_saved": len(a), "rows_new": len(b), "rows_matched": len(both),
            "max_abs_diff": float(diff.max()) if len(both) else float("nan"),
            "n_different": int((diff > 0).sum()), "exact": bool(len(both) == len(a) == len(b) and (diff == 0).all())}


def part_c(d) -> dict:
    r = X.learned_refit(d, "C", "tcn_corr@wape", fit_periods={}, val_windows=None, test_split="test")
    out = {"epochs": r["epochs"], "epochs_saved": X.run_config("C", "tcn_corr@wape")["epochs"]}
    out["tcn_corr (per seed)"] = compare(r["pred"], "model_C_tcn_corr@wape", ["seed", "horizon", "approach_id", "bin"])
    out["tcn_corr_ens (final)"] = compare(X.ensemble(r["pred"], "C"), "model_C_tcn_corr_ens@wape",
                                          ["horizon", "approach_id", "bin"])
    return out


def part_a(d) -> dict:
    r = X.learned_refit(d, "A", "grin_none_corr@wape", fit_periods={}, val_windows=None, test_split="test")
    out = {"epochs": r["epochs"], "epochs_saved": X.run_config("A", "grin_none_corr@wape")["epochs"]}
    out["grin_none_corr (per seed)"] = compare(r["pred"], "model_A_grin_none_corr@wape",
                                               ["train_seed", "seed", "approach_id", "bin"])
    ens = X.ensemble(r["pred"], "A")
    out["grin_none_corr_ens"] = compare(ens, "model_A_grin_none_corr_ens@wape", ["seed", "approach_id", "bin"])
    tau = json.loads((find_run("model_A_route") / "config.json").read_text())["tau_min"]
    out["route_A (final)"] = compare(X.route_refit(d, ens, "train", "test", tau=tau), "model_A_route",
                                     ["seed", "approach_id", "bin"])
    return out


def part_b(d) -> dict:
    r = X.learned_refit(d, "B", "ignnk_dist@wape", fit_periods={}, val_windows=None, test_split="test")
    out = {"epochs": r["epochs"], "epochs_saved": X.run_config("B", "ignnk_dist@wape")["epochs"]}
    p = r["pred"]
    out["ignnk_dist (per seed)"] = compare(p, "model_B_ignnk_dist@wape", ["train_seed", "fold", "approach_id", "bin"])
    key = ["fold", "approach_id", "bin"]
    first = {c: "first" for c in p.columns if c not in key + ["y_hat", "train_seed"]}
    ens = p.groupby(key, sort=False, as_index=False).agg({**first, "y_hat": "mean"})
    out["ignnk_dist_ens (final, road-class level)"] = compare(ens, "model_B_ignnk_dist_ens@wape", key)
    parts = []
    for f in S.load_folds():
        inp = S.model_inputs(d, "B", fold=f.fold)
        F = build_features(inp, "train")
        parts.append(GlobalProfile().fit(inp, F, "train").predict(
            inp, F, prediction_rows(d, "B", "test", fold=f.fold), fold=f.fold))
    out["global_profile (road-class level)"] = compare(pd.concat(parts, ignore_index=True),
                                                       "baseline_B_global_profile", key)
    return out


def summarise():
    rows = []
    for part in ("A", "B", "C"):
        f = OUT / f"{part}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        for comp, v in r.items():
            if isinstance(v, dict):
                rows.append({"task": part, "component": comp, "epochs_rerun": r["epochs"],
                             "epochs_saved": r["epochs_saved"], **v, "seconds_part": r["seconds"],
                             "commit": r["commit"]})
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "reproducibility.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print(T.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "C"])
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.summarise:
        summarise()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.part}.json"
    if f.exists():
        print(f"{args.part}: already saved, skipped")
        return
    from src.evaluate import git_commit
    d = load_pilot()
    t0 = time.time()
    r = {"A": part_a, "B": part_b, "C": part_c}[args.part](d)
    r["seconds"] = round(time.time() - t0, 1)
    r["commit"] = git_commit()
    f.write_text(json.dumps(r, indent=2, default=float))
    print(json.dumps(r, indent=2, default=float))


if __name__ == "__main__":
    main()
