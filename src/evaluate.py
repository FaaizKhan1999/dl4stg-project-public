"""Scoring under the frozen evaluation protocol (docs/notes/eval-protocol.md).

Prediction format (one row per predicted bin):
    task      "A" | "B" | "C"
    fold      int (Task B) or None
    seed      int (Task A) or None
    horizon   int bins (Task C) or None
    approach_id, bin (tz-aware PKT; for Task C the TARGET bin), y_hat (float)

    res = score(pred, data, task="A", split="test")
    save_run("hist_avg", pred, res, config={...})
"""
from __future__ import annotations

import json
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import dataset as DS
from src import splits as S
from src.data.load import REPO_ROOT, TZ

PRED_COLS = ["task", "fold", "seed", "horizon", "approach_id", "bin", "y_hat"]
RUNS_DIR = DS.RUNS_DIR          # results/runs unless DL4STG_DATASET says otherwise
LEADERBOARD = DS.LEADERBOARD
VARIANTS = ("main", "main_no_uncertain_suspect", "appendix")
BLOCK_BUCKETS = [0, 30, 60, 120, 240, 480, 780]
BLOCK_LABELS = ["15-30", "45-60", "75-120", "135-240", "255-480", "495-780"]
# files the pipeline itself rewrites; they do not make the recorded commit "dirty"
SELF_WRITTEN = ("results/tables/leaderboard.csv", "data/splits/pilot/MANIFEST.json")
# "dirty" means the code or split definitions differ from the commit; result tables and figures
# that a run writes itself do not count (they made later runs of one script look dirty)
CODE_PATHS = ("src", "scripts", "tests", "configs", "requirements.txt", "data/splits")
# new files that are not in git yet also make a run "dirty" (they were invisible before)
UNTRACKED_PATHS = ("src", "scripts", "configs")
# Task C: how complete the input window of the forecast approach was (at the origin)
WINDOW_LEVELS = ("full (0 of 8 missing)", "partial (1-4 of 8 missing)", "mostly missing (5-8 of 8)")


class MissingPredictions(ValueError):
    pass


# ------------------------------------------------------------------ metrics
def metrics(y: np.ndarray, yhat: np.ndarray, mape_ok: np.ndarray) -> dict:
    """MAE, RMSE over all rows; MAPE (%) only where mape_ok (not low_volume, y > 0)."""
    e = yhat - y
    m = mape_ok & (y > 0)
    return {
        "n": int(len(y)),
        "WAPE": float(np.sum(np.abs(e)) / np.sum(y)) if len(y) and np.sum(y) > 0 else np.nan,
        "MAE": float(np.mean(np.abs(e))) if len(y) else np.nan,
        "RMSE": float(np.sqrt(np.mean(e ** 2))) if len(y) else np.nan,
        "MAPE": float(100 * np.mean(np.abs(e[m]) / y[m])) if m.any() else np.nan,
        "n_mape": int(m.sum()),
    }


def scale_free(g: pd.DataFrame) -> dict:
    """Task B: MAE/RMSE on counts divided by the approach's training-period median
    (rows without a training median are skipped), and MAE after oracle rescaling."""
    ok = np.isfinite(g["scale"].to_numpy(float))
    yn = (g["y"] / g["scale"]).to_numpy(float)[ok]
    pn = (g["y_hat"] / g["scale"]).to_numpy(float)[ok]
    eo = (g["y_hat_os"] - g["y"]).to_numpy(float)
    y = g["y"].to_numpy(float)
    return {"MAE_norm": float(np.mean(np.abs(pn - yn))) if ok.any() else np.nan,
            "RMSE_norm": float(np.sqrt(np.mean((pn - yn) ** 2))) if ok.any() else np.nan,
            "WAPE_norm": float(np.sum(np.abs(pn - yn)) / np.sum(yn)) if ok.any() and np.sum(yn) > 0 else np.nan,
            "n_norm": int(ok.sum()),
            "MAE_oracle_scale": float(np.mean(np.abs(eo))) if len(eo) else np.nan,
            "WAPE_oracle_scale": float(np.sum(np.abs(eo)) / np.sum(y)) if len(eo) and np.sum(y) > 0 else np.nan}


def _metrics_frame(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in (df.groupby(by, dropna=False) if by else [((), df)]):
        key = key if isinstance(key, tuple) else (key,)
        r = {**dict(zip(by, key)),
             **metrics(g["y"].to_numpy(float), g["y_hat"].to_numpy(float),
                       ~g["low_volume"].to_numpy(bool))}
        if "scale" in g:
            r.update(scale_free(g))
        rows.append(r)
    return pd.DataFrame(rows)


def train_median(data: dict) -> pd.Series:
    """Per-approach median observed count over the training period. Used ONLY inside
    evaluate.py for Task B normalisation; never passed to a model."""
    c = data["counts_15min"]
    c = c[S.in_period(c["bin"], "train") & c["observed"].astype(bool)]
    return c.groupby("approach_id")["count"].median()


def prediction_rows(data: dict, task: str, split: str = "test", *, seed: int | None = None,
                    fold: int | None = None, horizon: int | None = None) -> pd.DataFrame:
    """(approach_id, bin) a model must predict for one seed / fold / horizon (appendix set, so
    every scored bin in every variant is covered). For Task C `bin` is the target bin."""
    req = _required(data, task, split)
    col, val = {"A": ("seed", seed), "B": ("fold", fold), "C": ("horizon", horizon)}[task]
    r = req[req[col] == val] if val is not None else req
    r = r[r["in_appendix"] | r["in_main"]]
    cols = ["approach_id", "bin"] + (["origin_bin"] if task == "C" else [])
    return r[cols].drop_duplicates().reset_index(drop=True)


# ------------------------------------------------------------------ truth & keys
def _truth(data: dict) -> pd.DataFrame:
    c = data["counts_15min"][["approach_id", "bin", "count", "observed", "dark", "low_light",
                              "uncertain", "suspect_low", "low_volume"]].copy()
    for col in ["observed", "dark", "low_light", "uncertain", "suspect_low", "low_volume"]:
        c[col] = c[col].astype(bool)
    return c.rename(columns={"count": "y"})


def _norm_pred(pred: pd.DataFrame, task: str) -> pd.DataFrame:
    missing = set(PRED_COLS) - set(pred.columns)
    if missing:
        raise ValueError(f"prediction frame lacks columns {sorted(missing)}")
    p = pred[pred["task"] == task].copy()
    if p.empty:
        raise MissingPredictions(f"no predictions for task {task}")
    p["bin"] = pd.to_datetime(p["bin"])
    if p["bin"].dt.tz is None:
        p["bin"] = p["bin"].dt.tz_localize(TZ)
    else:
        p["bin"] = p["bin"].dt.tz_convert(TZ)
    if p["y_hat"].isna().any():
        raise ValueError(f"{int(p['y_hat'].isna().sum())} predictions are NaN")
    return p


def _required(data: dict, task: str, split: str) -> pd.DataFrame:
    """All (group, approach_id, bin) that must be predicted, with variant membership columns."""
    t = _truth(data)
    t = t[S.in_period(t["bin"], split)]
    targets = S.load_targets()
    main = S.scorable(t, targets)
    app = S.scorable(t, targets, appendix=True)
    t["in_main"], t["in_appendix"] = main, app
    if task == "A":
        out = []
        for seed in S.SEEDS:
            m = S.load_gap_masks(split, seed)
            r = m.merge(t, on=["approach_id", "bin"], how="left")
            r["seed"] = seed
            r["in_appendix"] = r["in_main"]  # masks hold main-scorable bins only (see protocol)
            out.append(r)
        r = pd.concat(out, ignore_index=True)
        r["group"] = "seed=" + r["seed"].astype(str)
        return r
    if task == "B":
        out = []
        for f in S.load_folds():
            r = t[t["approach_id"].isin(f.scored) & t["in_appendix"]].copy()
            r["fold"], r["subset"] = f.fold, "held_out_site"
            nc = t[(t["approach_id"] == S.NEW_CAMERA) & t["observed"]].copy()
            nc["in_main"] = ~nc["dark"] & ~nc["low_light"]
            nc["in_appendix"] = True
            nc["fold"], nc["subset"] = f.fold, "new_camera"
            out += [r, nc]
        r = pd.concat(out, ignore_index=True)
        r["group"] = "fold=" + r["fold"].astype(str)
        return r
    if task == "C":
        o = S.load_forecast_origins(split).rename(columns={"target_bin": "bin"})
        r = o.merge(t.drop(columns=["in_main", "in_appendix"]), on=["approach_id", "bin"], how="left")
        r = r.rename(columns={"main": "in_main"})
        r["in_appendix"] = True
        r["group"] = "horizon=" + r["horizon"].astype(str)
        return r
    raise ValueError(task)


def _key(task: str) -> list[str]:
    return {"A": ["seed"], "B": ["fold"], "C": ["horizon"]}[task] + ["approach_id", "bin"]


# ------------------------------------------------------------------ neighbour observability
def _neighbour_status(req: pd.DataFrame, data: dict, task: str, split: str) -> pd.DataFrame:
    """Per required row, as the model sees it (hidden and held-out bins count as unobserved;
    Task C at the origin bin):
      neighbours           'observed' (at least one) / 'none_observed' / 'no_neighbours'
      neighbours_observed  'none' / 'some' / 'all' of the approach's neighbours / 'no_neighbours'"""
    nb = S.load_neighbours()
    c = data["counts_15min"]
    ids = sorted(c["approach_id"].unique())
    O = c.pivot(index="approach_id", columns="bin", values="observed").reindex(ids).fillna(False).astype(bool)
    N = pd.DataFrame(0, index=ids, columns=ids)
    for a, lst in nb.items():
        if a in N.index:
            N.loc[a, [x for x in lst if x in N.columns]] = 1
    deg = N.sum(axis=1)
    has_nb = deg > 0
    col = pd.Index(O.columns)
    out = pd.Series(index=req.index, dtype=object)
    share = pd.Series(index=req.index, dtype=object)
    groups = {"A": "seed", "B": "fold", "C": "horizon"}[task]
    for gval, g in req.groupby(groups):
        Og = O.copy()
        if task == "A":
            m = S.load_gap_masks(split, int(gval))
            ri = Og.index.get_indexer(m["approach_id"])
            ci = col.get_indexer(m["bin"])
            arr = Og.to_numpy().copy()
            arr[ri, ci] = False
            Og = pd.DataFrame(arr, index=Og.index, columns=col)
        elif task == "B":
            f = next(x for x in S.load_folds() if x.fold == int(gval))
            Og.loc[list(f.held_out)] = False
        cnt = N.to_numpy() @ Og.to_numpy().astype(int)
        when = g["origin_bin"] if task == "C" else g["bin"]
        v = cnt[Og.index.get_indexer(g["approach_id"]), col.get_indexer(when)]
        hn = has_nb.reindex(g["approach_id"]).to_numpy()
        dg = deg.reindex(g["approach_id"]).to_numpy()
        out.loc[g.index] = np.where(~hn, "no_neighbours", np.where(v > 0, "observed", "none_observed"))
        share.loc[g.index] = np.where(~hn, "no_neighbours", np.where(
            v == 0, "none", np.where(v >= dg, "all", "some")))
    return pd.DataFrame({"neighbours": out, "neighbours_observed": share})


def _window_status(req: pd.DataFrame, data: dict, window: int = S.WINDOW) -> np.ndarray:
    """Task C: completeness of the forecast approach's input window (origin - W + 1 .. origin)."""
    c = data["counts_15min"]
    ids = sorted(c["approach_id"].unique())
    O = c.pivot(index="approach_id", columns="bin", values="observed").reindex(ids).fillna(False)
    col = pd.Index(O.columns)
    O = O.to_numpy(bool)
    a = pd.Index(ids).get_indexer(req["approach_id"])
    o = col.get_indexer(req["origin_bin"])
    n_obs = sum(O[a, o - k] for k in range(window))
    miss = window - n_obs
    return np.where(miss == 0, WINDOW_LEVELS[0], np.where(miss <= window // 2, WINDOW_LEVELS[1],
                                                          WINDOW_LEVELS[2]))


# ------------------------------------------------------------------ score
def score(pred: pd.DataFrame, data: dict, task: str, split: str = "test") -> dict:
    """Score predictions for one task on the frozen splits.

    Raises MissingPredictions if any main-scored bin lacks a prediction; warns about extra
    predictions and about missing appendix-only bins. Returns a dict with
      headline  dict of the main numbers (Task A: seed 0; B: pooled over folds; C: pooled horizons)
      summary   tidy frame: variant x subset x group -> n, MAE, RMSE, MAPE
      breakdowns tidy frame: variant x subset x group x (by, level) -> metrics
    """
    p = _norm_pred(pred, task)
    req = _required(data, task, split)
    key = _key(task)
    for k in key[:1]:
        p[k] = p[k].astype("Int64")
        req[k] = req[k].astype("Int64")
    if p.duplicated(key).any():
        raise ValueError(f"{int(p.duplicated(key).sum())} duplicate predictions for key {key}")
    j = req.merge(p[key + ["y_hat"]], on=key, how="left")
    miss_main = j["in_main"] & j["y_hat"].isna()
    if miss_main.any():
        ex = j.loc[miss_main, key].head(3).to_dict("records")
        raise MissingPredictions(f"{int(miss_main.sum())} scored bins have no prediction, e.g. {ex}")
    miss_app = j["in_appendix"] & ~j["in_main"] & j["y_hat"].isna()
    if miss_app.any():
        warnings.warn(f"{int(miss_app.sum())} appendix-only bins have no prediction; "
                      "appendix variant is computed on the bins that do")
    extra = len(p) - p.merge(req[key], on=key).shape[0]
    if extra > 0:
        warnings.warn(f"{extra} predictions are not scored bins (ignored)")

    j = j[j["y_hat"].notna()].copy()
    j["site"] = j["approach_id"].str.split("-").str[0]
    j["hour"] = j["bin"].dt.hour
    nbs = _neighbour_status(j, data, task, split)
    j["neighbours"], j["neighbours_observed"] = nbs["neighbours"], nbs["neighbours_observed"]
    if "subset" not in j:
        j["subset"] = "all"
    if task == "A":
        j["block"] = np.where(j["is_long"], "long (>=75 min)", "short (<75 min)")
        j["block_len"] = pd.cut(j["block_len_min"], BLOCK_BUCKETS, labels=BLOCK_LABELS).astype(str)
    if task == "C":
        j["window"] = _window_status(j, data)
    if task == "B":
        j["scale"] = j["approach_id"].map(train_median(data))
        j.loc[~(j["scale"] > 0), "scale"] = np.nan
        # oracle scale: per fold x approach, match prediction median to truth median on main bins
        mm = j[j["in_main"]].groupby(["fold", "approach_id"])
        ratio = (mm["y"].median() / mm["y_hat"].median()).replace([np.inf, -np.inf], np.nan)
        r = pd.MultiIndex.from_frame(j[["fold", "approach_id"]])
        j["y_hat_os"] = j["y_hat"] * ratio.reindex(r).fillna(1.0).to_numpy()

    by_cols = {"A": ["block", "block_len", "site", "approach_id", "hour", "neighbours"],
               "B": ["site", "approach_id", "hour", "neighbours"],
               "C": ["horizon", "site", "approach_id", "hour", "neighbours", "window"]}[task]
    by_cols = by_cols + ["neighbours_observed"]
    summ, brk = [], []
    for variant in VARIANTS:
        if variant == "appendix":
            v = j[j["in_appendix"]]
        else:
            v = j[j["in_main"]]
            if variant == "main_no_uncertain_suspect":
                v = v[~v["uncertain"] & ~v["suspect_low"]]
        for subset, vs in v.groupby("subset"):
            pooled = [("pooled", vs)] if task != "A" else []
            for gname, gv in pooled + list(vs.groupby("group")):
                m = _metrics_frame(gv, [])
                m.insert(0, "group", gname)
                m.insert(0, "subset", subset)
                m.insert(0, "variant", variant)
                summ.append(m)
                for b in by_cols:
                    bm = _metrics_frame(gv, [b]).rename(columns={b: "level"})
                    bm["level"] = bm["level"].astype(str)
                    bm.insert(0, "by", b)
                    bm.insert(0, "group", gname)
                    bm.insert(0, "subset", subset)
                    bm.insert(0, "variant", variant)
                    brk.append(bm)
    summary = pd.concat(summ, ignore_index=True)
    breakdowns = pd.concat(brk, ignore_index=True)

    main = summary[(summary["variant"] == "main") & (summary["subset"] != "new_camera")]
    if task == "A":
        h = main[main["group"] == "seed=0"].iloc[0]
        seeds = main[main["group"].str.startswith("seed=")]
        headline = {"WAPE": h["WAPE"], "MAE": h["MAE"], "RMSE": h["RMSE"], "MAPE": h["MAPE"],
                    "n_bins": int(h["n"]),
                    "WAPE_seed_mean": float(seeds["WAPE"].mean()),
                    "WAPE_seed_std": float(seeds["WAPE"].std(ddof=0)),
                    "MAE_seed_mean": float(seeds["MAE"].mean()),
                    "MAE_seed_std": float(seeds["MAE"].std(ddof=0))}
        b0 = breakdowns[(breakdowns["variant"] == "main") & (breakdowns["group"] == "seed=0")
                        & (breakdowns["by"] == "block")].set_index("level")
        for lvl, tag in [("short (<75 min)", "short"), ("long (>=75 min)", "long")]:
            if lvl in b0.index:
                headline[f"MAE_{tag}"] = float(b0.loc[lvl, "MAE"])
                headline[f"WAPE_{tag}"] = float(b0.loc[lvl, "WAPE"])
    else:
        h = main[main["group"] == "pooled"].iloc[0]
        headline = {"WAPE": h["WAPE"], "MAE": h["MAE"], "RMSE": h["RMSE"], "MAPE": h["MAPE"],
                    "n_bins": int(h["n"])}
        if task == "B":
            for k in ("MAE_norm", "RMSE_norm", "WAPE_norm", "MAE_oracle_scale", "WAPE_oracle_scale"):
                headline[k] = float(h[k])
            nc = summary[(summary["variant"] == "main") & (summary["subset"] == "new_camera")
                         & (summary["group"] == "pooled")]
            if len(nc):
                headline["MAE_new_camera_6808-NS"] = float(nc["MAE"].iloc[0])
                headline["MAE_oracle_scale_new_camera_6808-NS"] = float(nc["MAE_oracle_scale"].iloc[0])
                headline["WAPE_new_camera_6808-NS"] = float(nc["WAPE"].iloc[0])
                headline["WAPE_oracle_scale_new_camera_6808-NS"] = float(nc["WAPE_oracle_scale"].iloc[0])
        if task == "C":
            for hz, r in main[main["group"].str.startswith("horizon=")].set_index("group").iterrows():
                headline[f"MAE_h{hz.split('=')[1]}"] = float(r["MAE"])
                headline[f"WAPE_h{hz.split('=')[1]}"] = float(r["WAPE"])
    app = summary[(summary["variant"] == "appendix") & (summary["subset"] != "new_camera")]
    app = app[app["group"] == ("seed=0" if task == "A" else "pooled")]
    if len(app):
        headline["MAE_appendix"] = float(app["MAE"].iloc[0])
    headline = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in headline.items()}
    return {"task": task, "split": split, "headline": headline,
            "summary": summary, "breakdowns": breakdowns}


# ------------------------------------------------------------------ tables
TIDY_BY = ("block", "block_len", "horizon", "site", "neighbours", "hour", "window",
           "neighbours_observed")


def mean_over_seeds(scores: list[dict], seeds: list) -> dict:
    """One score() result per training seed -> the per-seed MEAN (the headline convention for
    learned models): headline metrics averaged, plus <metric>_seed_std for WAPE / MAE keys and
    n_seeds; summary and breakdowns averaged per row, with WAPE_seed_std and MAE_seed_std."""
    def agg(frames, keys):
        x = pd.concat([f.assign(_seed=s) for f, s in zip(frames, seeds)], ignore_index=True)
        x[keys] = x[keys].astype(str)
        num = [c for c in x.columns if c not in keys + ["_seed"] and pd.api.types.is_numeric_dtype(x[c])]
        g = x.groupby(keys, sort=False)[num]
        m = g.mean()
        sd = g.std(ddof=0)[[c for c in ("WAPE", "MAE") if c in num]].add_suffix("_seed_std")
        return pd.concat([m, sd], axis=1).reset_index()
    heads = [s["headline"] for s in scores]
    h = {k: round(float(np.mean([x[k] for x in heads])), 4) for k in heads[0]
         if isinstance(heads[0][k], (int, float, np.floating))}
    h.update({f"{k}_seed_std": round(float(np.std([x[k] for x in heads])), 4)
              for k in heads[0] if k.startswith(("WAPE", "MAE")) and not k.endswith("_std")})
    h["n_seeds"] = len(scores)
    return {"task": scores[0]["task"], "split": scores[0]["split"], "headline": h,
            "summary": agg([s["summary"] for s in scores], ["variant", "subset", "group"]),
            "breakdowns": agg([s["breakdowns"] for s in scores],
                              ["variant", "subset", "group", "by", "level"])}


def tidy(name: str, res: dict, task: str) -> pd.DataFrame:
    """One model's overall + main-variant breakdowns, aggregated as in Table III and
    results/tables/baselines_task*.csv: Task A mean (and std) over the 3 seeds; Task B and C
    pooled over folds / horizons."""
    s, b = res["summary"], res["breakdowns"]
    s = s[s["variant"] == "main"]
    b = b[(b["variant"] == "main") & b["by"].isin(TIDY_BY)]
    cols = ["n", "WAPE", "MAE", "RMSE", "MAPE"] + (
        ["WAPE_norm", "WAPE_oracle_scale", "MAE_norm", "RMSE_norm", "MAE_oracle_scale"]
        if task == "B" else [])
    if task == "A":  # mean +- std over seeds
        rows = []
        for (by, lvl), g in [(("overall", "all"), s)] + list(b.groupby(["by", "level"])):
            r = {"baseline": name, "subset": "all", "breakdown": by, "level": lvl,
                 "n": int(g["n"].mean())}
            for c in ["WAPE", "MAE", "RMSE", "MAPE"]:
                r[c], r[c + "_std"] = g[c].mean(), g[c].std(ddof=0)
            rows.append(r)
        return pd.DataFrame(rows)
    cols += [c for c in ("WAPE_seed_std", "MAE_seed_std") if c in s]   # learned models, per-seed mean
    s = s[s["group"] == "pooled"].assign(breakdown="overall", level="all")
    b = b[b["group"] == "pooled"].rename(columns={"by": "breakdown"})
    out = pd.concat([s, b], ignore_index=True)
    out.insert(0, "baseline", name)
    return out[["baseline", "subset", "breakdown", "level"] + cols]


# ------------------------------------------------------------------ runs
def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                *CODE_PATHS] + [f":!{x}" for x in SELF_WRITTEN],
                               cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        untracked = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                    *UNTRACKED_PATHS], cwd=REPO_ROOT, capture_output=True,
                                   text=True).stdout
        untracked = any(line.startswith("??") for line in untracked.splitlines())
        return sha + ("-dirty" if dirty or untracked else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def save_run(name: str, pred: pd.DataFrame, scores: dict | list[dict], config: dict) -> Path:
    """Write results/runs/<YYYYMMDD-HHMM>_<name>/ (config, predictions, metrics, breakdowns).
    Call rebuild_leaderboard() after the last run of a script.

    `scores` is one score() result or a list of them (one per task).
    """
    scores = [scores] if isinstance(scores, dict) else scores
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run = f"{stamp}_{name}"
    d = RUNS_DIR / run
    d.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    (d / "config.json").write_text(json.dumps({**config, "run_name": name, "git_commit": commit},
                                              indent=2, default=str))
    pred.to_parquet(d / "predictions.parquet", index=False)
    (d / "metrics.json").write_text(json.dumps(
        {f"{s['task']}_{s['split']}": s["headline"] for s in scores}, indent=2, default=str))
    br = []
    for s in scores:
        for part in ("summary", "breakdowns"):
            x = s[part].copy()
            x.insert(0, "table", part)
            x.insert(0, "split", s["split"])
            x.insert(0, "task", s["task"])
            br.append(x)
    pd.concat(br, ignore_index=True).to_csv(d / "breakdowns.csv", index=False, float_format="%.5g")

    # the leaderboard is NOT written here (that would modify a tracked file mid-run);
    # scripts call rebuild_leaderboard() once at the end, after all runs.
    return d


# ------------------------------------------------------------------ leaderboard
LB_METRICS = ("WAPE", "MAE", "RMSE", "MAPE", "WAPE_norm", "WAPE_oracle_scale",
              "MAE_norm", "RMSE_norm", "MAE_oracle_scale", "n_bins")


def _model_name(run_dir: Path, cfg: dict) -> str:
    """The save_run name, i.e. the run folder without its timestamp (e.g. baseline_A_low_rank,
    smoke_hist_avg_test), so a smoke test and a baseline never share a key. Learned Task A and C
    runs (and learned Task B runs) add their training loss (model_C_gru@wape, model_A_mlp@huber,
    model_B_ignnk_dist@wape): the leaderboard keeps the
    latest run per loss, and find_run('model_C_gru@wape') finds it."""
    name = cfg.get("run_name") or run_dir.name.split("_", 1)[1]
    if cfg.get("label"):         # a relabelled run (scripts/label_run.py), e.g. ...@insample
        return f"{name}@{cfg['label']}"
    loss = cfg.get("hyperparameters", {}).get("loss")
    if name.startswith(("model_A_", "model_B_", "model_C_")) and loss:
        name = f"{name}@{loss}"
    return name


def _suffix(cfg: dict) -> str | None:
    """What follows '@' in a run's leaderboard name: its label if it has one, else its loss."""
    return cfg.get("label") or cfg.get("hyperparameters", {}).get("loss")


def rebuild_leaderboard(runs_dir: Path = RUNS_DIR, out: Path = LEADERBOARD) -> pd.DataFrame:
    """Regenerate leaderboard.csv from results/runs/*/metrics.json.

    One row per (model, task, split): the latest run. A run covers all seeds (Task A) or folds
    (Task B) of its model, so this is also the latest per seed/fold. Older runs of the same key
    get a SUPERSEDED file (naming the run that replaced them); nothing is deleted.
    """
    rows = []
    for d in sorted(p for p in runs_dir.iterdir() if (p / "metrics.json").exists()):
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        for key, h in json.loads((d / "metrics.json").read_text()).items():
            task, split = key.split("_", 1)
            rows.append({"run": d.name, "model": _model_name(d, cfg), "task": task, "split": split,
                         **{k: h.get(k, np.nan) for k in LB_METRICS},
                         "git_commit": cfg.get("git_commit", "unknown")})
    lb = pd.DataFrame(rows)
    if lb.empty:
        return lb
    lb = lb.sort_values("run")  # run names start with a timestamp
    latest = lb.groupby(["model", "task", "split"])["run"].transform("last")
    old = lb[lb["run"] != latest]
    for run, by in old.groupby("run")["run"]:
        newer = sorted(set(latest[old.index[old["run"] == run]]))
        (runs_dir / run / "SUPERSEDED").write_text("superseded by: " + ", ".join(newer) + "\n")
    for run in set(latest):
        (runs_dir / run / "SUPERSEDED").unlink(missing_ok=True)
    lb = lb[lb["run"] == latest].sort_values(["task", "split", "model"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    lb.to_csv(out, index=False, float_format="%.4f")
    return lb


def check_leaderboard(lb: pd.DataFrame) -> list[str]:
    """Problems: dirty or unknown commits, or commits that do not exist in git."""
    problems = []
    for c in sorted(set(lb["git_commit"].astype(str))):
        if c.endswith("-dirty") or c == "unknown":
            problems.append(f"commit {c}")
            continue
        ok = subprocess.run(["git", "cat-file", "-e", f"{c}^{{commit}}"], cwd=REPO_ROOT,
                            capture_output=True).returncode == 0
        if not ok:
            problems.append(f"commit {c} not in git")
    return problems


# ------------------------------------------------------------------ paired significance
def find_run(run: str | Path, runs_dir: Path = RUNS_DIR) -> Path:
    """A run folder: a path, a folder name, or a save_run name (e.g. 'model_C_gru',
    'baseline_C_pooled_ridge_ar') -> its latest run. 'model_C_mlp@huber': the latest run of that
    name trained with that loss (config hyperparameters.loss); 'model_C_tcn_corr@insample': the
    latest run of that name relabelled 'insample' (config label, scripts/label_run.py). A
    relabelled run is found only by its label."""
    if isinstance(run, str) and "@" in run:
        name, suffix = run.split("@", 1)
        hits = [h for h in sorted(runs_dir.glob(f"*_{name}")) if h.name.split("_", 1)[1] == name
                and _suffix(json.loads((h / "config.json").read_text())) == suffix]
        if not hits:
            raise FileNotFoundError(f"no run named {name} with loss or label {suffix}")
        return hits[-1]
    p = Path(run)
    if p.is_dir():
        return p
    if (runs_dir / str(run)).is_dir():
        return runs_dir / str(run)
    hits = sorted(runs_dir.glob(f"*_{run}"))
    hits = [h for h in hits if h.name.split("_", 1)[1] == str(run)
            and not json.loads((h / "config.json").read_text() if (h / "config.json").exists() else "{}").get("label")]
    if not hits:
        raise FileNotFoundError(f"no run named {run} in {runs_dir}")
    return hits[-1]


def _day_errors(pred: pd.DataFrame, data: dict, task: str, split: str, scale: str = "raw"):
    """Main-scored rows of one prediction set, with |error| and y, keyed for pairing.
    One frame per (training seed, mask seed): learned Task C runs hold one prediction per training
    seed (column `seed`); Task A runs one per frozen mask seed (column `seed`) and, for learned
    models with several training seeds, per training seed (column `train_seed`, also Task B).
    Returns ({(train_seed, mask_seed): frame}, key); None where a level does not apply.

    scale (Task B only, held-out sites; as in score()): "raw" counts; "norm" truth and prediction
    divided by the approach's training median (WAPE_norm); "oracle" the prediction rescaled per
    (fold, approach) so that its median over the main-scored bins equals the truth's
    (WAPE_oracle_scale; the ratio is fixed on the full split, not per bootstrap resample)."""
    if scale != "raw" and task != "B":
        raise ValueError("scale 'norm' / 'oracle' is for Task B")
    key = _key(task)
    req = _required(data, task, split)
    req = req[req["in_main"] & (req.get("subset", "all") != "new_camera")]
    p = pred.copy()
    tcol = {"A": "train_seed", "B": "train_seed", "C": "seed"}.get(task)
    if tcol and tcol in p and p[tcol].notna().any():
        groups = {s: g for s, g in p.groupby(tcol)}
    else:
        groups = {None: p}
    extra = ["is_long"] if task == "A" else []
    out = {}
    for s, g in groups.items():
        g = _norm_pred(g, task)
        for k in key[:1]:
            g[k] = g[k].astype("Int64")
        r = req.copy()
        r[key[0]] = r[key[0]].astype("Int64")
        j = r.merge(g[key + ["y_hat"]], on=key, how="left")
        if j["y_hat"].isna().any():
            raise MissingPredictions(f"{int(j['y_hat'].isna().sum())} scored bins lack a prediction")
        if scale == "norm":
            med = j["approach_id"].map(train_median(data))
            j = j[med > 0].copy()
            j["y"], j["y_hat"] = j["y"] / med[med > 0], j["y_hat"] / med[med > 0]
        elif scale == "oracle":
            g2 = j.groupby(["fold", "approach_id"])
            ratio = (g2["y"].transform("median") / g2["y_hat"].transform("median"))
            j["y_hat"] = j["y_hat"] * ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        j["abs_err"] = (j["y_hat"] - j["y"]).abs()
        j = j[key + ["group", "y", "abs_err"] + extra]
        if task == "A":   # one frame per mask seed
            for ms, jm in j.groupby("seed", sort=True):
                out[(s, int(ms))] = jm.reset_index(drop=True)
        else:
            out[(s, None)] = j
    return out, key


def paired_bootstrap(run_a, run_b, task: str = "C", n: int = 2000, block: str = "day",
                     seed: int = 0, data: dict | None = None, split: str = "test",
                     scale: str = "raw") -> pd.DataFrame:
    """Paired block bootstrap of WAPE(A) - WAPE(B) on the same main-scored bins.

    Test DAYS (the date of the scored bin; Task C: the target bin, which is on the origin's day)
    are resampled with replacement, keeping all bins of a day together; both runs are scored on
    each resample. A run's WAPE in a resample is the mean over its frames (_day_errors): Task C
    learned models average their training seeds (the per-seed-mean headline); Task A averages
    the frozen mask seeds (and, for learned models, the training seeds), each mask seed's WAPE
    on its own hidden bins. Rows: 'pooled' and, for Task C, each horizon; for Task A, short
    (< 75 min) and long blocks. Columns: WAPE_a, WAPE_b, diff (A - B; negative = A better),
    ci_lo, ci_hi (95 %, percentile), p_a_better (share of resamples with diff < 0), n_days,
    n_bins (scored bins of one mask seed / training seed, summed over mask seeds for Task A).
    Task B: pooled over folds (held-out sites; 6808-NS excluded), learned models averaging their
    training seeds; `scale` raw / norm / oracle as in _day_errors."""
    if block != "day":
        raise ValueError("only day blocks are implemented")
    if data is None:
        data = DS.load()
    runs = [find_run(r) for r in (run_a, run_b)]
    errs = [_day_errors(pd.read_parquet(r / "predictions.parquet"), data, task, split, scale)[0] for r in runs]
    key = _key(task)
    refs = {}   # mask seed -> reference keys
    for e in errs:
        for (_, ms), f in e.items():   # same scored bins, same order (both come from _required)
            k = f[key].reset_index(drop=True)
            if ms in refs and not k.equals(refs[ms]):
                raise ValueError("the two runs are not scored on the same bins")
            refs.setdefault(ms, k)
    days = np.array(sorted(set().union(*(set(f["bin"].dt.tz_convert(TZ).dt.date)
                                          for e in errs for f in e.values()))))
    didx = pd.Index(days)
    if task == "A":
        groups = [("pooled", lambda f: np.ones(len(f), bool)), ("short", lambda f: ~f["is_long"].to_numpy(bool)),
                  ("long", lambda f: f["is_long"].to_numpy(bool))]
    else:
        g0 = next(iter(errs[0].values()))["group"]
        groups = [("pooled", lambda f: np.ones(len(f), bool))]
        if task == "C":
            groups += [(g, (lambda f, g=g: f["group"].to_numpy() == g)) for g in sorted(set(g0))]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n).astype(float)  # [n, D]
    rows = []
    for gname, sel in groups:
        def per_day(frames):    # [D, F] sums of |e| and y per day, per frame
            ae, y = [], []
            for f in frames.values():
                m = sel(f)
                di = didx.get_indexer(f["bin"].dt.tz_convert(TZ).dt.date)[m]
                ae.append(np.bincount(di, f["abs_err"].to_numpy()[m], len(days)))
                y.append(np.bincount(di, f["y"].to_numpy()[m], len(days)))
            return np.stack(ae, 1), np.stack(y, 1)

        def wape(frames, w):    # w [k, D] -> [k] mean over frames of the WAPE
            ae, y = per_day(frames)
            return ((w @ ae) / (w @ y)).mean(1)
        one = np.ones((1, len(days)))
        wa, wb = wape(errs[0], one)[0], wape(errs[1], one)[0]
        d = wape(errs[0], W) - wape(errs[1], W)
        lo, hi = np.percentile(d, [2.5, 97.5])
        nb = sum(int(sel(f).sum()) for (ts, _), f in errs[1].items() if ts == next(iter(errs[1]))[0])
        rows.append({"group": gname, "WAPE_a": wa, "WAPE_b": wb, "diff": wa - wb,
                     "ci_lo": lo, "ci_hi": hi, "p_a_better": float(np.mean(d < 0)),
                     "n_days": len(days), "n_bins": nb})
    out = pd.DataFrame(rows)
    out.insert(0, "run_b", runs[1].name)
    out.insert(0, "run_a", runs[0].name)
    return out


