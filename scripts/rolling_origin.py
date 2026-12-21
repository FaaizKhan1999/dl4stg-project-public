"""Rolling-origin robustness check (chunk 10), Tasks A and C. A ROBUSTNESS CHECK ONLY: the two
extra test windows are the main validation windows (val1, val2), which were used to choose the
models and their settings.

    python scripts/rolling_origin.py --task C        # refits, predictions -> results/rolling_origin/
    python scripts/rolling_origin.py --summarise     # table with CIs, pooled over the windows

Windows (built like the main one: fit period, one epoch-choice week, test week(s)):
    roll2  fit 6 - 26 Sep (train_roll2)   epoch choice 27 Sep - 3 Oct (val_roll2)   test 4 - 10 Oct (val2)
    roll1  fit 6 Sep - 3 Oct (train_tune) epoch choice 4 - 10 Oct (val2)            test 11 - 17 Oct (val)
    main   fit 6 Sep - 10 Oct (train)     (chosen on val1 + val2)                    test 18 Oct - 4 Nov
Final models and best baselines (final_models.csv / summary_main.csv), chosen settings kept:
    Task A  route_A (tau = 120 min; grin_none_corr's 3-seed ensemble + linear interpolation) vs
            the hybrid
    Task C  tcn_corr's 3-seed ensemble vs ridge_ar_l1
The learned models re-select only their epoch count by early stopping on the epoch-choice week,
fitted on the window's fit period, then are refitted on it for that many epochs. Task A masks and
Task C origins: the frozen val / val2 files (test) and val_roll2 (epoch choice), all built with the
main rules and seeds (scripts/make_roll_splits.py). The main window uses the saved test runs.
Differences: WAPE(final) - WAPE(baseline), 95 % CI from a day-block bootstrap (2000 resamples);
pooled over the three windows by resampling days within each window and pooling the errors.
Writes results/tables/rolling_origin.csv.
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

from src import evaluate as E  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run  # noqa: E402
from src.models import experiments as X  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
OUT = REPO_ROOT / "results" / "rolling_origin"     # predictions (parquet, not committed)
WINDOWS = {"roll2": {"fit": "train_roll2", "choice": "val_roll2", "test": "val2", "dates": "4-10 Oct"},
           "roll1": {"fit": "train_tune", "choice": "val2", "test": "val", "dates": "11-17 Oct"},
           "main": {"fit": "train", "choice": None, "test": "test", "dates": "18 Oct-4 Nov"}}
PAIRS = {"A": {"final": ("route_A", "grin_none_corr@wape"), "baseline": "hybrid_interp_lowrank"},
         "C": {"final": ("tcn_corr ensemble", "tcn_corr@wape"), "baseline": "ridge_ar_l1"}}
MAIN_RUNS = {"A": ("model_A_route", "baseline_A_hybrid_interp_lowrank"),
             "C": ("model_C_tcn_corr_ens@wape", "baseline_C_ridge_ar_l1")}


MIN_EPOCHS = 3        # a selected epoch count below this is also reported with the main run's count


def refit(d, task: str):
    """Each window, each part written as soon as it is done; parts already saved are skipped:
    <task>_<window>_learned.parquet (per-seed predictions) + _meta.json (epochs, validation curve),
    _final.parquet (Task A route_A, Task C the ensemble), _baseline.parquet, and, when the selected
    epoch count is below MIN_EPOCHS, _final_mainepochs.parquet (refitted with the main run's epoch
    count; a sensitivity check, the selection rule is unchanged)."""
    OUT.mkdir(parents=True, exist_ok=True)
    _, learned = PAIRS[task]["final"]
    main_epochs = X.run_config(task, learned)["epochs"]
    for w, spec in WINDOWS.items():
        if w == "main":
            continue
        meta_f = OUT / f"{task}_{w}_meta.json"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        fits = {spec["choice"]: spec["fit"], spec["test"]: spec["fit"]}
        final_f = OUT / f"{task}_{w}_final.parquet"
        need_curve = task == "A" and "history" not in meta        # the validation curve is wanted for Task A
        if not final_f.exists() or need_curve:
            t0 = time.time()
            r = X.learned_refit(d, task, learned, fits, (spec["choice"],), spec["test"])
            r["pred"].to_parquet(OUT / f"{task}_{w}_learned.parquet", index=False)
            ens = X.ensemble(r["pred"], task)
            final = X.route_refit(d, ens, spec["fit"], spec["test"], tau=120) if task == "A" else ens
            final.to_parquet(final_f, index=False)
            meta = {"epochs": r["epochs"], "time_limited": r["time_limited"], "seconds": round(time.time() - t0, 1),
                    "per_seed_test_WAPE": X.test_wape(r["pred"], d, task, spec["test"]),
                    "final_test_WAPE": X.test_wape(final, d, task, spec["test"])[0],
                    "history": r["history"], "source": "refit"}
            meta_f.write_text(json.dumps(meta, indent=2, default=str))
            print(f"{task} {w}: epochs {meta['epochs']}, final {meta['final_test_WAPE']:.4f} ({meta['seconds']}s)", flush=True)
        base_f = OUT / f"{task}_{w}_baseline.parquet"
        if not base_f.exists():
            X.baseline_refit(d, task, PAIRS[task]["baseline"], spec["fit"], spec["test"]).to_parquet(base_f, index=False)
            print(f"{task} {w}: baseline saved", flush=True)
        sens_f = OUT / f"{task}_{w}_final_mainepochs.parquet"
        if meta.get("epochs", MIN_EPOCHS) < MIN_EPOCHS and not sens_f.exists():
            t0 = time.time()
            p = X.learned_fixed_epochs(d, task, learned, fits, spec["test"], main_epochs)
            ens = X.ensemble(p, task)
            final = X.route_refit(d, ens, spec["fit"], spec["test"], tau=120) if task == "A" else ens
            final.to_parquet(sens_f, index=False)
            meta["sensitivity_main_epochs"] = {"epochs": main_epochs, "per_seed_test_WAPE": X.test_wape(p, d, task, spec["test"]),
                                               "final_test_WAPE": X.test_wape(final, d, task, spec["test"])[0],
                                               "seconds": round(time.time() - t0, 1)}
            meta_f.write_text(json.dumps(meta, indent=2, default=str))
            print(f"{task} {w}: sensitivity with {main_epochs} epochs: {meta['sensitivity_main_epochs']}", flush=True)


def day_table(pred: pd.DataFrame, d, task: str, split: str) -> pd.DataFrame:
    """Per (mask seed, day): sum |error| and sum y over the main-scored bins (Task C: mask seed 0)."""
    errs, _ = E._day_errors(pred, d, task, split)
    rows = []
    for (_, ms), f in errs.items():
        f = f.assign(day=f["bin"].dt.tz_convert(E.TZ).dt.date, ms=ms if ms is not None else 0)
        rows.append(f.groupby(["ms", "day"])[["abs_err", "y"]].sum().reset_index())
    t = pd.concat(rows)
    return t.groupby(["ms", "day"], as_index=False)[["abs_err", "y"]].mean()   # mean over training seeds, if any


def wape(t: pd.DataFrame, weights=None) -> float:
    """Mean over mask seeds of sum |e| / sum y (weights: per-day bootstrap counts)."""
    w = np.ones(len(t)) if weights is None else weights
    g = t.assign(e=t["abs_err"] * w, yy=t["y"] * w).groupby("ms")[["e", "yy"]].sum()
    return float((g["e"] / g["yy"]).mean())


def summarise(n: int = 2000, seed: int = 0):
    d = load_pilot()
    rng = np.random.default_rng(seed)
    rows, tabs = [], {}
    for task in ("A", "C"):
        for w, spec in WINDOWS.items():
            if w == "main":
                fp = pd.read_parquet(find_run(MAIN_RUNS[task][0]) / "predictions.parquet")
                bp = pd.read_parquet(find_run(MAIN_RUNS[task][1]) / "predictions.parquet")
            else:
                fp = pd.read_parquet(OUT / f"{task}_{w}_final.parquet")
                bp = pd.read_parquet(OUT / f"{task}_{w}_baseline.parquet")
            tf, tb = day_table(fp, d, task, spec["test"]), day_table(bp, d, task, spec["test"])
            m = tf.merge(tb, on=["ms", "day"], suffixes=("_f", "_b"))
            tabs[(task, w)] = m
        for w in list(WINDOWS) + ["pooled"]:
            ws = list(WINDOWS) if w == "pooled" else [w]
            M = pd.concat([tabs[(task, x)].assign(win=x) for x in ws], ignore_index=True)
            f = M.rename(columns={"abs_err_f": "abs_err", "y_f": "y"})
            b = M.rename(columns={"abs_err_b": "abs_err", "y_b": "y"})
            est = wape(f) - wape(b)
            diffs = []
            days = M[["win", "day"]].drop_duplicates()
            for _ in range(n):
                wts = []
                for x, g in days.groupby("win"):
                    c = rng.multinomial(len(g), np.full(len(g), 1 / len(g)))
                    wts.append(pd.Series(c, index=pd.MultiIndex.from_frame(g)))
                wt = pd.concat(wts).reindex(pd.MultiIndex.from_frame(M[["win", "day"]])).to_numpy()
                diffs.append(wape(f, wt) - wape(b, wt))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"task": task, "window": w, "test_dates": "all three" if w == "pooled" else WINDOWS[w]["dates"],
                         "final_model": PAIRS[task]["final"][0], "baseline": PAIRS[task]["baseline"],
                         "WAPE_final": wape(f), "WAPE_baseline": wape(b), "diff": est, "ci_lo": lo, "ci_hi": hi,
                         "significant": "yes" if (hi < 0 or lo > 0) else "no", "rel_improvement": -est / wape(b),
                         "n_days": len(days), "overlaps_validation": w in ("roll1", "roll2", "pooled")})
    # sensitivity: windows whose selected epoch count was below MIN_EPOCHS, refitted with the main count
    for task in ("A", "C"):
        for w, spec in WINDOWS.items():
            sf = OUT / f"{task}_{w}_final_mainepochs.parquet"
            if w == "main" or not sf.exists():
                continue
            meta = json.loads((OUT / f"{task}_{w}_meta.json").read_text())
            tf = day_table(pd.read_parquet(sf), d, task, spec["test"])
            m = tf.merge(day_table(pd.read_parquet(OUT / f"{task}_{w}_baseline.parquet"), d, task, spec["test"]),
                         on=["ms", "day"], suffixes=("_f", "_b"))
            f = m.rename(columns={"abs_err_f": "abs_err", "y_f": "y"})
            b = m.rename(columns={"abs_err_b": "abs_err", "y_b": "y"})
            days = m["day"].drop_duplicates().to_numpy()
            diffs = []
            for _ in range(n):
                c = pd.Series(rng.multinomial(len(days), np.full(len(days), 1 / len(days))), index=days)
                wt = m["day"].map(c).to_numpy()
                diffs.append(wape(f, wt) - wape(b, wt))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            est = wape(f) - wape(b)
            rows.append({"task": task, "window": f"{w} (sensitivity: {meta['sensitivity_main_epochs']['epochs']} epochs, "
                                                  f"selected {meta['epochs']})",
                         "test_dates": WINDOWS[w]["dates"], "final_model": PAIRS[task]["final"][0],
                         "baseline": PAIRS[task]["baseline"], "WAPE_final": wape(f), "WAPE_baseline": wape(b), "diff": est,
                         "ci_lo": lo, "ci_hi": hi, "significant": "yes" if (hi < 0 or lo > 0) else "no",
                         "rel_improvement": -est / wape(b), "n_days": len(days), "overlaps_validation": True})
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "rolling_origin.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(T.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["A", "C"])
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.summarise:
        summarise(args.n)
    else:
        refit(load_pilot(), args.task)


if __name__ == "__main__":
    main()
