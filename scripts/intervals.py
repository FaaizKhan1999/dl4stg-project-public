"""80 % prediction intervals (chunk 10; src/models/intervals.py).

    python scripts/intervals.py --task C      # tcn_corr (final Task C model), 3 seeds
    python scripts/intervals.py --task A      # grin_none_corr, 3 seeds
    python scripts/intervals.py --task B      # global profile x level interval
    python scripts/intervals.py --calibrate --task C   # chunk 11: heads on val1, val2 and test
    python scripts/intervals.py --calibrate --task A
    python scripts/intervals.py --summarise   # tables + figure

Each task writes its interval predictions to results/intervals/<task>.parquet (not committed;
q10 / q90 per scored row, seed-averaged) and a check that the frozen models reproduce their runs'
predictions. --summarise scores them on the main-scored test bins: coverage of [q10, q90]
(target 0.80) and mean width (vehicles per 15 min), overall and by horizon (C), gap length (A) and
held-out approach (B; 6808-NS separately), before and after calibration (column `calibration`)
-> results/tables/intervals_summary.csv, intervals_breakdown.csv, intervals_conformal_corrections.csv, figure results/figures/final/intervals_1col.*

--calibrate (chunk 11, Tasks A and C): the quantile heads are refitted exactly as above (same
seeds; their test quantiles are checked against the saved ones) and also predict the two
validation windows, val1 (11-17 Oct) and val2 (4-10 Oct), with the final networks (features
fitted on train, as for test) -> results/intervals/<task>_cal.parquet (split, q10, q90,
seed-averaged). --summarise then adds split-conformal (CQR) calibrated intervals: score
max(q10 - y, y - q90) on the main-scored validation rows, per horizon (C) / gap-length bucket (A),
test intervals widened by the ceil((n + 1) 0.8)-th smallest score (src.models.intervals.calibrate).
Two calibration sets: "val1" (primary: the final networks and heads were fitted on train,
6 Sep - 10 Oct, which CONTAINS val2, so val2 scores are in-sample) and "val1+val2" (as requested;
reported alongside). Task B is not calibrated.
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
from src import splits as S  # noqa: E402
from src.data.features import build_features  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run  # noqa: E402
from src.models import intervals as I  # noqa: E402
from src.models.select import Runner  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
OUT = REPO_ROOT / "results" / "intervals"
GAPS = [(0, 60, "15-60"), (61, 120, "60-120"), (121, 240, "120-240"), (241, 10 ** 6, "240+")]


def maxdiff(p: pd.DataFrame, r: pd.DataFrame, key) -> float:
    """Largest |difference| between two prediction frames on their common keys."""
    j = p[key + ["y_hat"]].merge(r[key + ["y_hat"]], on=key, suffixes=("", "_ref"))
    if len(j) != len(p):
        return float("nan")
    return float((j["y_hat"] - j["y_hat_ref"]).abs().max())


def run_c(d, log=print):
    name = "tcn_corr@wape"
    inp = S.model_inputs(d, "C")
    F = build_features(inp, "train")
    tb = S.forecast_batches(d, "train", include_target=True)
    batch = S.forecast_batches(d, "test", origins=S.load_forecast_origins("test"))
    ref = pd.read_parquet(find_run(f"model_C_{name}") / "predictions.parquet")
    parts, check = [], {}
    for s in (0, 1, 2):
        sf, cf = OUT / f"C_seed{s}.parquet", OUT / f"C_seed{s}.json"
        if sf.exists() and cf.exists():             # saved by an earlier (interrupted) run
            parts.append(pd.read_parquet(sf))
            check[s] = json.loads(cf.read_text())["reproduction_max_abs_diff"]
            log(f"seed {s}: already saved, skipped")
            continue
        t0 = time.time()
        m, cfg = I.load_frozen("C", name, s, inp, F, "train", train_batch=tb)
        p = m.predict(batch, F)
        check[s] = maxdiff(p, ref[ref["seed"] == s], ["horizon", "approach_id", "bin"])
        heads = I.fit_tcn_quantiles(m, cfg["epochs"], seed=s, log=log)
        q = I.predict_tcn_quantiles(m, heads, batch, F).assign(train_seed=s)
        q.to_parquet(sf, index=False)
        cf.write_text(json.dumps({"reproduction_max_abs_diff": check[s], "seconds": round(time.time() - t0, 1)}))
        parts.append(q)
        log(f"seed {s}: reproduces run (max |diff| {check[s]:.2e}), {time.time() - t0:.0f}s")
    q = pd.concat(parts).groupby(["horizon", "approach_id", "bin"], as_index=False)[["q10", "q90"]].mean()
    return q, {"reproduction_max_abs_diff": check}


def run_a(d, log=print):
    name = "grin_none_corr@wape"
    R = Runner(d, "A")
    inp0, F0, _ = R.ctx("test", 0)
    ref = pd.read_parquet(find_run(f"model_A_{name}") / "predictions.parquet")
    parts, check = [], {}
    for s in (0, 1, 2):
        t0 = time.time()
        m, cfg = I.load_frozen("A", name, s, inp0, F0, "train")
        head = I.fit_grin_quantiles(m, cfg["epochs"], seed=s, log=log)
        for ms in S.SEEDS:
            inp, F, rows = R.ctx("test", ms)
            if ms == 0:
                p = m.predict(inp, F, rows, seed=ms)
                check[s] = maxdiff(p, ref[(ref["train_seed"] == s) & (ref["seed"] == ms)], ["approach_id", "bin"])
            parts.append(I.predict_grin_quantiles(m, head, inp, F, rows, ms).assign(train_seed=s))
        log(f"seed {s}: reproduces run (max |diff| {check[s]:.2e}), {time.time() - t0:.0f}s")
    q = pd.concat(parts).groupby(["seed", "approach_id", "bin"], as_index=False)[["q10", "q90"]].mean()
    return q, {"reproduction_max_abs_diff": check}


def run_b(d, log=print):
    targets = set(S.load_targets())
    p = pd.read_parquet(find_run("baseline_B_global_profile") / "predictions.parquet")
    parts, info = [], {}
    for f in S.load_folds():
        inp = S.model_inputs(d, "B", fold=f.fold)
        F = build_features(inp, "train")
        e = I.loso_level_log_errors(inp, F, targets)
        q10, q90 = np.quantile(e, I.Q)
        g = p[p["fold"] == f.fold][["fold", "approach_id", "bin", "y_hat"]].copy()
        g["q10"], g["q90"] = g["y_hat"] * np.exp(q10), g["y_hat"] * np.exp(q90)
        parts.append(g)
        info[f.fold] = {"n_approaches": int(len(e)), "log_q10": float(q10), "log_q90": float(q90)}
        log(f"fold {f.fold}: {info[f.fold]}")
    return pd.concat(parts, ignore_index=True), {"folds": info}


CAL_SPLITS = ("val", "val2", "test")


def cal_c(d, log=print):
    """Quantile heads (refitted as in run_c) on val1, val2 and test."""
    name = "tcn_corr@wape"
    inp = S.model_inputs(d, "C")
    F = build_features(inp, "train")
    tb = S.forecast_batches(d, "train", include_target=True)
    batches = {sp: S.forecast_batches(d, sp, origins=S.load_forecast_origins(sp)) for sp in CAL_SPLITS}
    parts, check = [], {}
    for s in (0, 1, 2):
        sf = OUT / f"C_cal_seed{s}.parquet"
        if sf.exists():
            parts.append(pd.read_parquet(sf))
            log(f"seed {s}: already saved, skipped")
            continue
        t0 = time.time()
        m, cfg = I.load_frozen("C", name, s, inp, F, "train", train_batch=tb)
        m.predict(batches["test"], F)                       # as in run_c (fills the same caches)
        heads = I.fit_tcn_quantiles(m, cfg["epochs"], seed=s, log=log)
        q = pd.concat([I.predict_tcn_quantiles(m, heads, batches[sp], F).assign(split=sp, train_seed=s)
                       for sp in CAL_SPLITS], ignore_index=True)
        q.to_parquet(sf, index=False)
        parts.append(q)
        log(f"seed {s}: {time.time() - t0:.0f}s")
    for s in (0, 1, 2):
        old = pd.read_parquet(OUT / f"C_seed{s}.parquet")
        new = parts[s][parts[s]["split"] == "test"]
        j = old.merge(new, on=["horizon", "approach_id", "bin"], suffixes=("", "_new"))
        check[s] = float(max((j["q10"] - j["q10_new"]).abs().max(), (j["q90"] - j["q90_new"]).abs().max())) \
            if len(j) == len(old) else float("nan")
    q = pd.concat(parts).groupby(["split", "horizon", "approach_id", "bin"], as_index=False)[["q10", "q90"]].mean()
    return q, {"test_quantiles_vs_saved_max_abs_diff": check}


def cal_a(d, log=print):
    """Quantile heads (refitted as in run_a) on val1, val2 and test, features fitted on train."""
    name = "grin_none_corr@wape"
    R = Runner(d, "A", fit_periods={"val": "train", "val2": "train"})
    inp0, F0, _ = R.ctx("test", 0)
    parts = []
    for s in (0, 1, 2):
        sf = OUT / f"A_cal_seed{s}.parquet"
        if sf.exists():
            parts.append(pd.read_parquet(sf))
            log(f"seed {s}: already saved, skipped")
            continue
        t0 = time.time()
        m, cfg = I.load_frozen("A", name, s, inp0, F0, "train")
        head = I.fit_grin_quantiles(m, cfg["epochs"], seed=s, log=log)
        ps = []
        for sp in CAL_SPLITS:
            for ms in S.SEEDS:
                inp, F, rows = R.ctx(sp, ms)
                ps.append(I.predict_grin_quantiles(m, head, inp, F, rows, ms).assign(split=sp, train_seed=s))
        q = pd.concat(ps, ignore_index=True)
        q.to_parquet(sf, index=False)
        parts.append(q)
        log(f"seed {s}: {time.time() - t0:.0f}s")
    q = pd.concat(parts).groupby(["split", "seed", "approach_id", "bin"], as_index=False)[["q10", "q90"]].mean()
    old = pd.read_parquet(OUT / "A.parquet")
    j = old.merge(q[q["split"] == "test"], on=["seed", "approach_id", "bin"], suffixes=("", "_new"))
    diff = float(max((j["q10"] - j["q10_new"]).abs().max(), (j["q90"] - j["q90_new"]).abs().max())) \
        if len(j) == len(old) else float("nan")
    return q, {"test_quantiles_vs_saved_max_abs_diff": diff}


def bucket(m):
    for lo, hi, lab in GAPS:
        if lo <= m <= hi:
            return lab
    return "?"


KEYS = {"A": ["seed", "approach_id", "bin"], "B": ["fold", "approach_id", "bin"], "C": ["horizon", "approach_id", "bin"]}
CAL_SETS = {"val1": ("val",), "val1+val2": ("val", "val2")}
NAMES = {"A": "grin_none_corr (quantile heads)", "B": "global profile x level interval", "C": "tcn_corr (quantile heads)"}


def scored(d, task: str, split: str, q: pd.DataFrame) -> pd.DataFrame:
    """Main-scored rows of `split` with y, their interval and the breakdown group."""
    key = KEYS[task]
    req = E._required(d, task, split)
    req = req[req["in_main"]]
    if task == "B":
        req = req.astype({"fold": int})
    j = req.merge(q[key + ["q10", "q90"]].astype({key[0]: int}), on=key, how="left")
    if j["q10"].isna().any():
        raise ValueError(f"{task} {split}: {int(j['q10'].isna().sum())} scored rows without an interval")
    if task == "A":
        j["group"] = j["block_len_min"].map(bucket)
    elif task == "C":
        j["group"] = j["horizon"].map(lambda h: f"{15 * h} min")
    else:
        j["group"] = j["approach_id"]
    return j


def stats(j: pd.DataFrame) -> pd.DataFrame:
    j = j.copy()
    j["inside"] = (j["y"] >= j["q10"]) & (j["y"] <= j["q90"])
    j["width"] = j["q90"] - j["q10"]
    j["below"], j["above"] = j["y"] < j["q10"], j["y"] > j["q90"]
    return j


def summarise():
    from src.viz.final_figs import intervals_fig
    d = load_pilot()
    rows, brk, corrs = [], [], []
    for task in ("A", "B", "C"):
        q = pd.read_parquet(OUT / f"{task}.parquet")
        base = scored(d, task, "test", q)
        variants = [("none", base)]
        if task != "B":
            qc = pd.read_parquet(OUT / f"{task}_cal.parquet")
            for cname, splits in CAL_SETS.items():
                cal = pd.concat([scored(d, task, sp, qc[qc["split"] == sp]) for sp in splits], ignore_index=True)
                cj, corr = I.calibrate(cal, base, "group")
                variants.append((cname, cj))
                corrs += [{"task": task, "calibration": cname, "group": g, "n_calibration": int((cal["group"] == g).sum()),
                           "correction": c} for g, c in corr.items()]
        for cname, j in variants:
            j = stats(j)
            if task == "B":
                subsets = [("held_out_site", j["subset"] == "held_out_site"),
                           ("6808-NS (new camera)", j["subset"] == "new_camera")]
            else:
                subsets = [("all", pd.Series(True, index=j.index))]
            for sub, sel in subsets:
                g = j[sel]
                rows.append({"task": task, "model": NAMES[task], "calibration": cname, "subset": sub, "n": len(g),
                             "coverage": g["inside"].mean(), "below_q10": g["below"].mean(),
                             "above_q90": g["above"].mean(), "mean_width": g["width"].mean(),
                             "mean_count": g["y"].mean(), "width_over_count": g["width"].sum() / g["y"].sum()})
            by = {"A": "gap_length", "B": "approach_id", "C": "horizon"}[task]
            s_ = j[j["subset"] == "held_out_site"] if task == "B" else j
            for lv, g in s_.groupby("group"):
                brk.append({"task": task, "calibration": cname, "by": by, "level": lv, "n": len(g),
                            "coverage": g["inside"].mean(), "mean_width": g["width"].mean(), "mean_count": g["y"].mean()})
    Sm, Bk, Cr = pd.DataFrame(rows), pd.DataFrame(brk), pd.DataFrame(corrs)
    Sm.to_csv(TAB / "intervals_summary.csv", index=False, float_format="%.4g")
    Bk.to_csv(TAB / "intervals_breakdown.csv", index=False, float_format="%.4g")
    Cr.to_csv(TAB / "intervals_conformal_corrections.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    for X in (Sm, Bk, Cr):
        print(X.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(intervals_fig())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["A", "B", "C"])
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.summarise:
        summarise()
        return
    if args.calibrate:
        f, fj = OUT / f"{args.task}_cal.parquet", OUT / f"{args.task}_cal.json"
        if f.exists() and fj.exists():
            print(f"{args.task} calibration inputs: already saved, skipped")
            return
        d = load_pilot()
        t0 = time.time()
        q, info = {"A": cal_a, "C": cal_c}[args.task](d)
        q.to_parquet(f, index=False)
        info["seconds"] = round(time.time() - t0, 1)
        fj.write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{args.task}.parquet").exists() and (OUT / f"{args.task}.json").exists():
        print(f"{args.task}: already saved, skipped")
        return
    d = load_pilot()
    t0 = time.time()
    q, info = {"A": run_a, "B": run_b, "C": run_c}[args.task](d)
    q.to_parquet(OUT / f"{args.task}.parquet", index=False)
    info["seconds"] = round(time.time() - t0, 1)
    (OUT / f"{args.task}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
