"""Run every classical baseline (step 4): tune on validation, report on test.

    python scripts/run_baselines.py               # all tasks
    python scripts/run_baselines.py --tasks A C   # a subset
    python scripts/run_baselines.py --tasks C --only ridge_ar_l1   # some baselines only: their
        # rows in baselines_task{C}.csv are replaced, the other rows and the figures are kept

Everything is fitted on the training period (6 Sep – 10 Oct). Hyperparameters are chosen on
the validation period (11–17 Oct): Task A by MAE averaged over the three seeds, Task B by
normalised MAE, Task C by pooled MAE. Test results -> results/runs/ (save_run),
results/tables/baselines_task{A,B,C}.csv, results/figures/baselines/.
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import evaluate as E  # noqa: E402
from src import splits as S  # noqa: E402
from src.baselines import forecasting as FC  # noqa: E402
from src.baselines import gap_filling as GF  # noqa: E402
from src.baselines import new_sites as NS  # noqa: E402
from src.data.features import build_features  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import (check_leaderboard, prediction_rows, rebuild_leaderboard,  # noqa: E402
                          save_run, score)
from src.viz import eda as V  # noqa: E402  (shared plot style + palette)

FIG = REPO_ROOT / "results" / "figures" / "baselines"
TAB = REPO_ROOT / "results" / "tables"
# Grids are ordered SIMPLEST FIRST: ties in the selection rule go to the earlier entry.
# low-rank: lower rank, then stronger ridge; IDW: lower power (0 = plain average);
# HA + decay: smaller alpha (closer to plain HA); ridge AR (and its absolute-error version
# ridge_ar_l1, L1 penalty in sklearn QuantileRegressor units): stronger regularisation.
LOWRANK_GRID = [{"rank": r, "ridge": rd} for r, rd in itertools.product([1, 2, 3, 4, 6, 8],
                                                                        [1.0, 0.3, 0.1, 0.03])]
GRIDS = {
    "low_rank": LOWRANK_GRID,
    "hybrid_interp_lowrank": LOWRANK_GRID,
    "idw_sites": [{"power": p} for p in [0, 0.5, 1, 2, 3]],
    "idw": [{"power": p} for p in [0, 0.5, 1, 2, 3]],
    "ha_decay": [{"alpha": a} for a in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]],
    "pooled_ridge_ar": [{"alpha": a} for a in [1000, 100, 10, 1, 0.1]],
    "ridge_ar_l1": [{"alpha": a} for a in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 0.0]],
}
TIE_TOL = 1e-3  # relative: within 0.1% of the best pooled error counts as a tie
COLORS = dict(zip(
    ["hist_avg", "linear_interp", "seasonal_naive", "day_scaled_ha", "low_rank", "idw_sites",
     "global_profile", "idw", "corridor", "gp_kriging",
     "last_value", "ha_decay", "arima_residual", "pooled_ridge_ar", "hybrid_interp_lowrank", "ridge_ar_l1"],
    [V.C[0], V.C[1], V.C[3], V.C[2], V.C[6], V.C[7],
     V.C[0], V.C[1], V.C[2], V.C[6],
     V.C[1], V.C[2], V.C[6], V.C[7], V.C[4], V.C[5]]))


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


# ------------------------------------------------------------------ per-task runners
# fit period per scoring split: tuning fits exclude val2 (train_tune); test uses all of train
FIT_PERIOD = {"val": "train_tune", "val2": "train_tune", "test": "train"}


class TaskA:
    def __init__(self, d):
        self.d, self.cache = d, {}

    def ctx(self, split, seed):
        if (split, seed) not in self.cache:
            m = S.load_gap_masks(split, seed)
            inp = S.model_inputs(self.d, "A", mask=m)
            self.cache[(split, seed)] = (inp, build_features(inp, FIT_PERIOD[split]),
                                         prediction_rows(self.d, "A", split, seed=seed))
        return self.cache[(split, seed)]

    def run(self, cls, hp, split):
        parts = []
        for seed in S.SEEDS:
            inp, F, rows = self.ctx(split, seed)
            parts.append(cls(**hp).fit(inp, F, FIT_PERIOD[split]).predict(inp, F, rows, seed=seed))
        pred = pd.concat(parts, ignore_index=True)
        return pred, quiet(score, pred, self.d, "A", split)

    @staticmethod
    def crit(res):
        return res["headline"]["MAE_seed_mean"]


class TaskB:
    def __init__(self, d):
        self.d, self.cache, self.models = d, {}, {}

    def ctx(self, fold, fit):
        if (fold, fit) not in self.cache:
            inp = S.model_inputs(self.d, "B", fold=fold)
            self.cache[(fold, fit)] = (inp, build_features(inp, fit))
        return self.cache[(fold, fit)]

    def run(self, cls, hp, split):
        fit = FIT_PERIOD[split]
        parts = []
        for f in S.load_folds():
            inp, F = self.ctx(f.fold, fit)
            key = (cls.name, json.dumps(hp), f.fold, fit)
            if key not in self.models:  # depends only on the fit period: reuse across splits
                self.models[key] = cls(**hp).fit(inp, F, fit)
            parts.append(self.models[key].predict(
                inp, F, prediction_rows(self.d, "B", split, fold=f.fold), fold=f.fold))
        pred = pd.concat(parts, ignore_index=True)
        return pred, quiet(score, pred, self.d, "B", split)

    @staticmethod
    def crit(res):
        return res["headline"]["WAPE_norm"]


class TaskC:
    def __init__(self, d):
        self.d = d
        self.inp = S.model_inputs(d, "C")
        self.F = {p: build_features(self.inp, p) for p in ("train_tune", "train")}
        self.train_batch = {p: S.forecast_batches(d, p, include_target=True)
                            for p in ("train_tune", "train")}
        self.batches = {s: S.forecast_batches(d, s) for s in ("val", "val2", "test")}
        self.models = {}

    def run(self, cls, hp, split):
        fit = FIT_PERIOD[split]
        key = (cls.name, json.dumps(hp), fit)
        if key not in self.models:
            kw = {"approaches": S.load_targets()} if cls is FC.ARIMAResidual else {}
            self.models[key] = cls(**hp).fit(self.inp, self.F[fit], fit,
                                             train_batch=self.train_batch[fit], **kw)
        pred = self.models[key].predict(self.batches[split], self.F[fit])
        return pred, quiet(score, pred, self.d, "C", split)

    @staticmethod
    def crit(res):
        return res["headline"]["MAE"]


def pooled_error(task, res) -> tuple[float, float]:
    """(total absolute error, total truth) on the main scored bins of one split, summed over
    seeds (A) or folds (B, on counts normalised by the approach's training median, held-out
    sites only) or horizons (C)."""
    s = res["summary"]
    s = s[s["variant"] == "main"]
    if task == "A":
        g = s[s["group"].str.startswith("seed=")]
        err = float((g["MAE"] * g["n"]).sum())
        return err, float((g["MAE"] * g["n"] / g["WAPE"]).sum())
    if task == "B":
        g = s[(s["group"] == "pooled") & (s["subset"] == "held_out_site")].iloc[0]
        err = float(g["MAE_norm"] * g["n_norm"])
        return err, err / float(g["WAPE_norm"])
    g = s[s["group"] == "pooled"].iloc[0]
    err = float(g["MAE"] * g["n"])
    return err, err / float(g["WAPE"])


def tune_value(R, cls, hp, task):
    """Pooled validation error: total absolute error over BOTH windows (and all seeds / folds /
    horizons), models fitted on train_tune. Also returns WAPE per window for reporting."""
    per = {w: pooled_error(task, R.run(cls, hp, w)[1]) for w in S.VAL_WINDOWS}
    total = sum(e for e, _ in per.values())
    return total, {w: round(e / y, 5) for w, (e, y) in per.items()}


def select(R, cls, grid, task):
    """Smallest pooled validation error; within TIE_TOL of it, the simplest (earliest) entry."""
    vals = [(hp, *tune_value(R, cls, hp, task)) for hp in grid]
    best = min(v for _, v, _ in vals)
    for hp, v, per in vals:
        if v <= best * (1 + TIE_TOL):
            return hp, v, per, vals


# ------------------------------------------------------------------ tables
def tidy(name, res, task):
    """Overall + main breakdowns for one baseline (src.evaluate.tidy, shared with the models)."""
    return E.tidy(name, res, task)


# ------------------------------------------------------------------ figures
def fig_lines(df, by, order, ylabel, title, path, xlabel, value="MAE", err=None, xpos=None):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(order)) if xpos is None else np.asarray(xpos, float)
    for name, g in df[df["breakdown"] == by].groupby("baseline", sort=False):
        g = g.set_index("level").reindex(order)
        ax.plot(x, g[value], marker="o", ms=4, color=COLORS.get(name), label=name)
        if err and err in g:
            ax.fill_between(x, g[value] - g[err], g[value] + g[err], color=COLORS.get(name),
                            alpha=0.12, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels(order if xpos is None else [f"{int(v)}" for v in x])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(path)
    plt.close(fig)


def fig_site_bars(df, path):
    d = df[(df["breakdown"] == "site") & (df["subset"] == "held_out_site")]
    names = list(dict.fromkeys(d["baseline"]))
    sites = sorted(d["level"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        g = d[d["baseline"] == n].set_index("level").reindex(sites)
        ax.bar(np.arange(len(sites)) + (i - (len(names) - 1) / 2) * w, g["MAE_norm"], width=w * 0.92,
               color=COLORS.get(n), label=n)
    ax.set_xticks(np.arange(len(sites)))
    ax.set_xticklabels(sites)
    ax.set_xlabel("held-out site")
    ax.set_ylabel("normalised MAE (÷ approach's training median)")
    ax.set_title("Task B: normalised MAE per held-out site (test)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)


def fig_examples(d, preds, top, path):
    truth = d["counts_15min"].set_index(["approach_id", "bin"])["count"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    # Task A: a 2-4 h block in seed 0 with the most observed bins around it the same day
    m = S.load_gap_masks("test", 0)
    obs = d["counts_15min"][d["counts_15min"]["observed"]]
    obs_day = obs.groupby(["approach_id", obs["bin"].dt.date]).size()
    cand = m[(m["block_len_min"] >= 120) & (m["block_len_min"] <= 240)].drop_duplicates("block_id")
    score_ = [obs_day.get((r.approach_id, r.bin.date()), 0) for r in cand.itertuples()]
    blk = cand.iloc[int(np.argmax(score_))]
    o = S.load_forecast_origins("test")
    oc = o[(o["horizon"] == 1) & (o["approach_id"] == "4803-NS")]
    cday = oc["target_bin"].dt.date.value_counts().index[0]
    cases = [("A", blk["approach_id"], blk["bin"].date(), m),
             ("B", "4803-NS", pd.Timestamp("2026-10-28").date(), None),
             ("C", "4803-NS", cday, None)]
    for ax, (task, aid, date, mask) in zip(axes, cases):
        bins = pd.date_range(pd.Timestamp(date, tz="Asia/Karachi") + pd.Timedelta(hours=6),
                             periods=52, freq="15min")
        y = truth.reindex(pd.MultiIndex.from_arrays([[aid] * 52, bins])).to_numpy()
        ax.plot(bins.hour + bins.minute / 60, y, color=V.INK, lw=1.5, label="truth (observed)")
        if task == "A":
            hb = mask[(mask["approach_id"] == aid) & (mask["bin"].dt.date == date)]["bin"]
            for b in hb:
                t0 = b.hour + b.minute / 60
                ax.axvspan(t0, t0 + 0.25, color=V.GRID, lw=0)
        for name in top[task]:
            p = preds[(task, name)]
            sel = (p["approach_id"] == aid) & (pd.to_datetime(p["bin"]).dt.date == date)
            if task == "A":
                sel &= p["seed"] == 0
            if task == "B":
                sel &= p["fold"] == next(f.fold for f in S.load_folds() if aid in f.scored)
            if task == "C":
                sel &= p["horizon"] == 1
            q = p[sel].set_index(pd.to_datetime(p.loc[sel, "bin"]))["y_hat"]
            q = q.reindex(bins)  # NaN between hidden blocks / missing bins -> line breaks
            ax.plot(bins.hour + bins.minute / 60, q.to_numpy(), color=COLORS.get(name), lw=1.5,
                    marker="o" if task == "A" else None, ms=3, label=name)
        V._tod_axis(ax)
        ax.set_ylim(bottom=0)
        ttl = {"A": "Task A gap filling (shaded = hidden)", "B": "Task B site held out",
               "C": "Task C forecast, h = 15 min"}[task]
        ax.set_title(f"{ttl}\n{aid}, {date}")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("count per 15 min")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--only", nargs="+", help="run only these baselines (rows merged into the tables, no figures)")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    d = load_pilot()
    families = {"A": (TaskA, GF.TASK_A), "B": (TaskB, NS.TASK_B), "C": (TaskC, FC.TASK_C)}
    all_tables, preds, timing, chosen = {}, {}, {}, {}
    for task in args.tasks:
        t0 = time.time()
        R = families[task][0](d)
        print(f"\n=== Task {task} (setup {time.time() - t0:.1f}s)")
        rows = []
        for cls in families[task][1]:
            if args.only and cls.name not in args.only:
                continue
            # tune on both validation windows (fits on train_tune), choose by the mean
            grid = GRIDS.get(cls.name, [{}])
            if cls.name == "corridor":  # reuses the IDW power chosen on validation
                grid = [{"idw_power": chosen.get(("B", "idw"), {}).get("power", 2.0)}]
            best, val, per_window = {}, None, None
            if not (cls.name == "gp_kriging" and task == "B"):  # GP: no hyperparameters to tune
                best, val, per_window, _ = select(R, cls, grid, task)
            chosen[(task, cls.name)] = best
            t1 = time.time()
            pred, res = R.run(cls, best, "test")
            timing[(task, cls.name)] = time.time() - t1
            preds[(task, cls.name)] = pred
            cfg = {"task": task, "baseline": cls.name, "hyperparameters": best,
                   "selection": "pooled validation error (sum of |e| over val1+val2, all seeds/folds; "
                                "Task B on normalised counts); ties within 0.1% -> simplest",
                   "val_pooled_abs_error": val, "val_wape_per_window": per_window,
                   "fit_period": "train", "tuned_on": "val1 (11-17 Oct) + val2 (4-10 Oct), fit on train_tune",
                   "seconds_fit_and_predict_test": round(timing[(task, cls.name)], 1)}
            save_run(f"baseline_{task}_{cls.name}", pred, res, cfg)
            rows.append(tidy(cls.name, res, task))
            h = res["headline"]
            print(f"  {cls.name:22s} hp={best} val_wape={per_window} "
                  f"test={json.dumps({k: v for k, v in h.items() if k != 'n_bins'})} "
                  f"({timing[(task, cls.name)]:.1f}s)")
        all_tables[task] = pd.concat(rows, ignore_index=True)

    # tracked outputs are written only now, after every run (so no run sees a half-updated tree)
    for task, tab in all_tables.items():
        path = TAB / f"baselines_task{task}.csv"
        if args.only and path.exists():
            old = pd.read_csv(path, low_memory=False)
            tab = pd.concat([old[~old["baseline"].isin(args.only)], tab], ignore_index=True)
        tab.to_csv(path, index=False, float_format="%.4g")
    if args.only:
        all_tables = {}  # figures need every baseline: not redrawn

    # figures
    if "A" in all_tables:
        t = all_tables["A"]
        fig_lines(t, "block_len", GF_BUCKETS, "MAE (mean ± std over seeds)",
                  "Task A: MAE by hidden-block length (test)", FIG / "A_mae_by_block_length.png",
                  "block length (min)", err="MAE_std")
        fig_lines(t, "hour", [str(h) for h in range(6, 19)], "MAE (mean over seeds)",
                  "Task A: MAE by hour of day (test)", FIG / "A_mae_by_hour.png", "hour")
    if "B" in all_tables:
        fig_site_bars(all_tables["B"], FIG / "B_norm_mae_by_site.png")
    if "C" in all_tables:
        fig_lines(all_tables["C"], "horizon", ["1", "2", "4"], "MAE", "Task C: MAE vs horizon (test)",
                  FIG / "C_mae_vs_horizon.png", "horizon (minutes)", xpos=[15, 30, 60])
    if set(all_tables) == {"A", "B", "C"}:
        top = {}
        for task, tab in all_tables.items():
            o = tab[(tab["breakdown"] == "overall") & (tab["subset"].isin(["all", "held_out_site"]))]
            key = "MAE_norm" if task == "B" else "MAE"
            top[task] = list(o.sort_values(key)["baseline"].head(3))
        fig_examples(d, preds, top, FIG / "example_days_top3.png")
    rt_path = TAB / "baselines_runtime_and_hyperparameters.json"
    rt = json.loads(rt_path.read_text()) if args.only and rt_path.exists() else {}
    rt.update({f"{t}:{n}": {"seconds_test": round(s, 1), "hyperparameters": chosen.get((t, n), {})}
               for (t, n), s in timing.items()})
    rt_path.write_text(json.dumps(rt, indent=2))
    lb = rebuild_leaderboard()
    print(f"leaderboard rebuilt: {len(lb)} rows; problems: {check_leaderboard(lb) or 'none'}")


GF_BUCKETS = ["15-30", "45-60", "75-120", "135-240", "255-480", "495-780"]

if __name__ == "__main__":
    main()
