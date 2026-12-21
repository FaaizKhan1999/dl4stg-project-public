"""Capture rates and capture-corrected evaluation, Lahore pilot (chunk 13; src/capture.py).

    python scripts/capture_rate.py --estimate   # triples and c_B per approach
    python scripts/capture_rate.py --evaluate   # Tasks A, B, C on true-volume counts (+ CI bounds)
    python scripts/capture_rate.py --figure

Analysis only: no new models, and nothing of the frozen results changes. The saved test predictions
of the final models and best baselines are rescored. Task B's global profile and the
validation-chosen IGNNK ensemble are refitted on corrected counts; the level regression is
evaluated leave-one-site-out. Writes new tables only, results/tables/capture_*.csv, and the
figure results/figures/final/capture_rate_1col.*.

Corrected count = count / c_B on the approaches with an estimate; the corrected evaluation is
scored on those approaches only. Bootstrap: paired day blocks, 2000 resamples, 95 % percentile CI.
Sensitivity: every c_B at its CI's lower bound, then at its upper bound.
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

from src import capture as CP  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
RUNS = {"A": [("final: route_A", "model_A_route"), ("best baseline: hybrid", "baseline_A_hybrid_interp_lowrank")],
        "C": [("final: tcn_corr ensemble", "model_C_tcn_corr_ens@wape"), ("best baseline: ridge_ar_l1", "baseline_C_ridge_ar_l1")]}
GROUPS = {"A": ("pooled", "short", "long"), "C": ("pooled", "horizon=1", "horizon=2", "horizon=4")}
VARIANTS = ("point", "ci_lo", "ci_hi")


def load_estimates() -> pd.DataFrame:
    return pd.read_csv(TAB / "capture_estimates.csv")


def c_map(est: pd.DataFrame, variant: str) -> dict:
    e = est[est["estimate"]]
    col = {"point": "c_hat", "ci_lo": "ci_lo", "ci_hi": "ci_hi"}[variant]
    return dict(zip(e["approach_id"], e[col]))


def estimate():
    d = load_pilot()
    t0 = time.time()
    T = CP.triples(d)
    T.to_csv(TAB / "capture_triples.csv", index=False, float_format="%.4g")
    est = CP.estimates(d, T)
    lp = CP.lane_proxy(d)
    a = d["approaches"].set_index("approach_id")
    out = pd.DataFrame({"approach_id": a.index, "target": a.index.isin(S.load_targets())}).merge(
        est.drop(columns=["target"]), on="approach_id", how="left")
    out["estimate"] = out["estimate"].fillna(False).astype(bool)
    out["n_triples"] = out["n_triples"].fillna(0).astype(int)
    out["lane_proxy"] = out["approach_id"].map(lp)
    out["core_lane_cameras"] = out["approach_id"].map(a["core_lane_cameras"])
    out.to_csv(TAB / "capture_estimates.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(f"{len(T)} candidate triples on the shortest path, {int(T['valid'].sum())} valid; detour ratio "
          f"{T['detour_ratio'].min():.2f}-{T['detour_ratio'].max():.2f}; {time.time() - t0:.0f}s")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def per_approach_check(frames: dict, factor: dict) -> float:
    """max |WAPE_corrected - WAPE_uncorrected| per approach (a constant scale cancels)."""
    worst = 0.0
    for f in frames.values():
        for aid, g in f.groupby("approach_id"):
            if aid not in factor:
                continue
            w0 = g["abs_err"].sum() / g["y"].sum()
            w1 = (g["abs_err"] * factor[aid]).sum() / (g["y"] * factor[aid]).sum()
            worst = max(worst, abs(w1 - w0))
    return worst


def evaluate_ac(d, est) -> tuple[pd.DataFrame, dict]:
    rows, checks = [], {}
    for task, runs in RUNS.items():
        frames = {}
        for label, run in runs:
            p = pd.read_parquet(E.find_run(run) / "predictions.parquet")
            frames[label] = E._day_errors(p, d, task, "test")[0]
        (la, fa), (lb, fb) = [(lab, frames[lab]) for lab, _ in runs]
        for variant in ("uncorrected",) + VARIANTS:
            cm = c_map(est, "point" if variant == "uncorrected" else variant)
            factor = {k: 1.0 if variant == "uncorrected" else 1 / v for k, v in cm.items()}
            if variant == "point":
                checks[task] = {lab: per_approach_check(fr, factor) for lab, fr in frames.items()}
            t = CP.scaled_bootstrap(fa, fb, factor, list(cm), GROUPS[task])
            rows.append(t.assign(task=task, counts=variant, a=la, b=lb, n_approaches=len(cm),
                                 approaches=" ".join(sorted(cm))))
    return pd.concat(rows, ignore_index=True), checks


def _b_metrics(pred: pd.DataFrame, d: dict, ids) -> dict:
    """Task B on the held-out-site test bins of approaches `ids`: raw WAPE, WAPE_norm (training
    median of `d`), oracle-scale WAPE and the mean |log level error| per (fold, approach), where the
    level error = log(median truth / median prediction) over the approach's scored test bins. Learned
    models: the seed ensemble (pass it)."""
    out = {}
    for scale in ("raw", "norm", "oracle"):
        fr = E._day_errors(pred, d, "B", "test", scale)[0]
        f = pd.concat(fr.values())
        f = f[f["approach_id"].isin(list(ids))]
        out[{"raw": "WAPE", "norm": "WAPE_norm", "oracle": "WAPE_oracle"}[scale]] = f["abs_err"].sum() / f["y"].sum()
    fr = E._day_errors(pred, d, "B", "test", "raw")[0]
    f = pd.concat(fr.values())
    f = f[f["approach_id"].isin(list(ids))].assign(y_hat=lambda x: np.nan)
    p = pred[pred["approach_id"].isin(list(ids))]
    j = f[["fold", "approach_id", "bin", "y"]].merge(
        p.groupby(["fold", "approach_id", "bin"], as_index=False)["y_hat"].mean().astype({"fold": "Int64"}),
        on=["fold", "approach_id", "bin"])
    lv = j.groupby(["fold", "approach_id"]).apply(lambda g: np.log(g["y"].median() / g["y_hat"].median()))
    out["mean_abs_log_level_error"] = float(lv.abs().mean())
    out["level_errors"] = {k[1]: round(float(v), 4) for k, v in lv.items()}
    return out


def evaluate_b(d, est) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.baselines.new_sites import GlobalProfile
    from src.data.features import build_features
    from src.models import experiments as X
    from src.models.level import CANDIDATES, LevelRegression, level_features, loso_errors, site_groups
    rows, lrows = [], []
    final = pd.read_parquet(E.find_run("model_B_ignnk_dist_ens@wape") / "predictions.parquet")
    for variant in ("uncorrected",) + VARIANTS:
        cm = c_map(est, "point")
        ids = sorted(cm)
        dv = d if variant == "uncorrected" else CP.corrected_data(d, c_map(est, variant))
        t0 = time.time()
        parts = []
        for f in S.load_folds():
            inp = S.model_inputs(dv, "B", fold=f.fold)
            F = build_features(inp, "train")
            parts.append(GlobalProfile().fit(inp, F, "train").predict(inp, F, E.prediction_rows(dv, "B", "test", fold=f.fold),
                                                                     fold=f.fold))
        gp = pd.concat(parts, ignore_index=True)
        m = _b_metrics(gp, dv, ids)
        rows.append({"counts": variant, "model": "global profile x road-class level", **m,
                     "seconds": round(time.time() - t0, 1)})
        t0 = time.time()
        if variant == "uncorrected":
            ens = final        # the saved final run (reproduced exactly, chunk 11)
        else:
            r = X.learned_refit(dv, "B", "ignnk_dist@wape", fit_periods={}, val_windows=None, test_split="test")
            p = r["pred"]
            key = ["fold", "approach_id", "bin"]
            first = {c: "first" for c in p.columns if c not in key + ["y_hat", "train_seed"]}
            ens = p.groupby(key, sort=False, as_index=False).agg({**first, "y_hat": "mean"})
        m = _b_metrics(ens, dv, ids)
        rows.append({"counts": variant, "model": "final: IGNNK (distance x heading) ensemble, road-class level", **m,
                     "epochs": None if variant == "uncorrected" else r["epochs"], "seconds": round(time.time() - t0, 1)})
        # levels, leave-one-site-out over every target approach (log training median)
        med = E.train_median(dv)
        tg = [x for x in S.load_targets() if med.get(x, 0) > 0]
        a = dv["approaches"]
        Xf, y = level_features(a).loc[tg], np.log(med.loc[tg].astype(float))
        groups = site_groups(a).loc[tg]
        lr = LevelRegression().fit(a, med, targets=tg)
        err = loso_errors(Xf, y, groups, dict(CANDIDATES)[lr.choice])
        ai = a.set_index("approach_id")
        rc = {}
        for x in tg:       # road-class level without the approach's own site
            other = [z for z in tg if ai.loc[z, "site_id"] != ai.loc[x, "site_id"]]
            same = [z for z in other if ai.loc[z, "road_class"] == ai.loc[x, "road_class"]]
            rc[x] = abs(float(y[x] - np.log(med.loc[same or other].median())))
        rc = pd.Series(rc)
        lrows.append({"counts": variant, "level_regression_choice": lr.choice,
                      "loso_abs_log_error_level_regression": float(err.loc[ids].mean()),
                      "loso_abs_log_error_road_class": float(rc.loc[ids].mean()),
                      "loso_abs_log_error_level_regression_all_targets": float(err.mean()),
                      "loso_abs_log_error_road_class_all_targets": float(rc.mean()),
                      "per_approach_level_regression": json.dumps({k: round(float(v), 3) for k, v in err.loc[ids].items()}),
                      "per_approach_road_class": json.dumps({k: round(float(v), 3) for k, v in rc.loc[ids].items()})})
        print(variant, rows[-2]["WAPE"], rows[-1]["WAPE"], lrows[-1]["loso_abs_log_error_level_regression"], flush=True)
    B = pd.DataFrame(rows)
    B["level_errors"] = B["level_errors"].map(json.dumps)
    return B, pd.DataFrame(lrows)


def evaluate():
    d = load_pilot()
    est = load_estimates()
    t0 = time.time()
    AC, checks = evaluate_ac(d, est)
    AC.to_csv(TAB / "capture_corrected_AC.csv", index=False, float_format="%.5g")
    (TAB / "capture_scale_check.json").write_text(json.dumps(
        {"max_abs_per_approach_WAPE_change": checks, "note": "per-approach WAPE with y and y_hat both / c_B"}, indent=2))
    print(f"A, C done ({time.time() - t0:.0f}s); per-approach check {checks}", flush=True)
    Bt, Lv = evaluate_b(d, est)
    Bt.to_csv(TAB / "capture_corrected_B.csv", index=False, float_format="%.5g")
    Lv.to_csv(TAB / "capture_levels_B.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    for X_ in (AC, Bt.drop(columns=["level_errors"]), Lv.drop(columns=[c for c in Lv if c.startswith("per_")])):
        print(X_.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def figure():
    from src.viz.final_figs import capture_rate_fig
    print(capture_rate_fig())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.estimate:
        estimate()
    if args.evaluate:
        evaluate()
    if args.figure:
        figure()


if __name__ == "__main__":
    main()
