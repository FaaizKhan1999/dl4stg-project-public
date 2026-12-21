"""Learning curve (chunk 10): test WAPE against the number of training days, Tasks A and C.

    python scripts/learning_curve.py --task C --models tcn_corr@wape tcn@wape ridge_ar_l1 ha_decay
    python scripts/learning_curve.py --task A --models grin_none_corr@wape hybrid_interp_lowrank day_scaled_ha
    python scripts/learning_curve.py --summarise          # table, slopes, figure

Each model is refitted on the LAST n days of the training period (6 Sep - 10 Oct; n = 14, 21, 28)
and scored on the frozen test set. Learned models keep their chosen hyperparameters; only the
epoch count is re-selected, by early stopping on the pooled validation error over val1 + val2,
with the models fitted on the last min(n, 28) days of train_tune (6 Sep - 3 Oct; for n = 28 that
is all of train_tune), then refitted on the last n days of train. Baselines (chosen
hyperparameters) are fitted on the last n days of train. n = 35 is the full training period: the
existing main runs (the same procedure, so not rerun). route_A (tau = 120 min) is built from each
n's grin_none_corr ensemble and linear interpolation (no fit) whenever grin_none_corr@wape is run.
Per-seed WAPE of the learned models (3 training seeds) gives the band.
Writes results/tables/learning_curve/<task>_<model>_n<n>.csv, one file per point as soon as it is
done (points already saved are skipped on a restart); --summarise writes
results/tables/learning_curve_task{A,C}.csv and learning_curve_slopes.csv and the figure
results/figures/final/learning_curve_1col.*.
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

from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run  # noqa: E402
from src.models import experiments as X  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
OUT = TAB / "learning_curve"
NS = (14, 21, 28)
TUNE = {14: "tune_last14", 21: "tune_last21", 28: "train_tune"}
FINAL = {14: "train_last14", 21: "train_last21", 28: "train_last28"}
FULL_RUNS = {"A": {"grin_none_corr@wape": "model_A_grin_none_corr@wape", "route": "model_A_route",
                   "hybrid_interp_lowrank": "baseline_A_hybrid_interp_lowrank",
                   "day_scaled_ha": "baseline_A_day_scaled_ha"},
             "C": {"tcn_corr@wape": "model_C_tcn_corr@wape", "tcn@wape": "model_C_tcn@wape",
                   "ridge_ar_l1": "baseline_C_ridge_ar_l1", "ha_decay": "baseline_C_ha_decay"}}


def full_rows(d, task: str, name: str) -> list[dict]:
    """n = 35: the main run's test predictions, scored the same way."""
    run = find_run(FULL_RUNS[task][name])
    p = pd.read_parquet(run / "predictions.parquet")
    cfg = json.loads((run / "config.json").read_text())
    w = X.test_wape(p, d, task, "test")
    return [{"task": task, "model": name, "n_days": 35, "seed": i if len(w) > 1 else None, "test_WAPE": v,
             "epochs": cfg.get("epochs"), "source": run.name} for i, v in enumerate(w)]


def point_file(task: str, name: str, n: int) -> Path:
    return OUT / f"{task}_{name.replace('@', '_')}_n{n}.csv"


def run_point(d, task: str, name: str, n: int) -> pd.DataFrame:
    """One learning-curve point (model, n days); route_A rows come with grin_none_corr's."""
    t0 = time.time()
    if n == 35:
        rows = full_rows(d, task, name) + (full_rows(d, task, "route") if name == "grin_none_corr@wape" else [])
        return pd.DataFrame(rows)
    rows = []
    if "@" in name:
        r = X.learned_refit(d, task, name, {"val": TUNE[n], "val2": TUNE[n], "test": FINAL[n]}, ("val", "val2"), "test")
        w = X.test_wape(r["pred"], d, task, "test")
        rows += [{"task": task, "model": name, "n_days": n, "seed": i, "test_WAPE": v, "epochs": r["epochs"],
                  "time_limited": r["time_limited"], "seconds": r["seconds"], "source": "refit"}
                 for i, v in enumerate(w)]
        if name == "grin_none_corr@wape":
            rp = X.route_refit(d, X.ensemble(r["pred"], "A"), FINAL[n], "test", tau=120)
            rows.append({"task": task, "model": "route", "n_days": n, "seed": None,
                         "test_WAPE": X.test_wape(rp, d, "A", "test")[0], "source": "refit (tau = 120)"})
    else:
        p = X.baseline_refit(d, task, name, FINAL[n], "test")
        rows.append({"task": task, "model": name, "n_days": n, "seed": None,
                     "test_WAPE": X.test_wape(p, d, task, "test")[0], "seconds": round(time.time() - t0, 1),
                     "source": "refit"})
    return pd.DataFrame(rows)


def run_model(d, task: str, name: str):
    """Every point of one model, each written as soon as it is done; points already saved are
    skipped (a restart repeats only the point that was running)."""
    for n in NS + (35,):
        f = point_file(task, name, n)
        if f.exists():
            print(f"{task} {name} n={n}: already saved, skipped", flush=True)
            continue
        t0 = time.time()
        df = run_point(d, task, name, n)
        df.to_csv(f, index=False, float_format="%.6g")
        print(f"{task} {name} n={n}: {[round(v, 4) for v in df['test_WAPE']]} ({time.time() - t0:.0f}s)", flush=True)


def summarise():
    from src.viz.final_figs import learning_curve_fig
    parts = [pd.read_csv(p) for p in sorted(OUT.glob("*.csv"))]
    L = pd.concat(parts, ignore_index=True)
    rows = []
    for (task, model), g in L.groupby(["task", "model"]):
        m = g.groupby("n_days")["test_WAPE"].agg(["mean", "min", "max", "std", "count"]).reset_index()
        for _, r in m.iterrows():
            rows.append({"task": task, "model": model, "n_days": int(r["n_days"]), "test_WAPE": r["mean"],
                         "seed_min": r["min"], "seed_max": r["max"], "seed_std": r["std"], "n_seeds": int(r["count"])})
    T = pd.DataFrame(rows)
    for t in ("A", "C"):
        T[T["task"] == t].to_csv(TAB / f"learning_curve_task{t}.csv", index=False, float_format="%.5g")
    # slope over the last two points (28 -> 35 days), per 7 days
    sl = []
    learned = {"A": ["grin_none_corr@wape", "route"], "C": ["tcn_corr@wape", "tcn@wape"]}
    base = {"A": ["hybrid_interp_lowrank", "day_scaled_ha"], "C": ["ridge_ar_l1", "ha_decay"]}
    for (task, model), g in T.groupby(["task", "model"]):
        g = g.set_index("n_days")["test_WAPE"]
        sl.append({"task": task, "model": model, "kind": "learned" if model in learned[task] else "baseline",
                   "WAPE_14": g.get(14), "WAPE_28": g.get(28), "WAPE_35": g.get(35),
                   "slope_last_two_per_7_days": g.get(35) - g.get(28), "change_14_to_35": g.get(35) - g.get(14)})
    S_ = pd.DataFrame(sl)
    gaps = []
    for task in ("A", "C"):
        g = T[T["task"] == task].pivot(index="n_days", columns="model", values="test_WAPE")
        for lm in learned[task]:
            bb = g[base[task]].min(axis=1)
            for n in g.index:
                gaps.append({"task": task, "learned": lm, "n_days": n, "best_baseline_WAPE": bb[n],
                             "learned_WAPE": g.loc[n, lm], "gap": g.loc[n, lm] - bb[n]})
    G = pd.DataFrame(gaps)
    S_.to_csv(TAB / "learning_curve_slopes.csv", index=False, float_format="%.5g")
    G.to_csv(TAB / "learning_curve_gap.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(S_.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(G.pivot_table(index=["task", "learned"], columns="n_days", values="gap").to_string(float_format=lambda v: f"{v:+.4f}"))
    print(learning_curve_fig())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["A", "C"])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.summarise:
        summarise()
        return
    d = load_pilot()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        run_model(d, args.task, name)


if __name__ == "__main__":
    main()
