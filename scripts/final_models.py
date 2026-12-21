"""Final model per task, chosen by VALIDATION only (never test).

    python scripts/final_models.py

Candidates: every run on the leaderboard of the task (learned models, their seed ensembles, routes
and stacks), plus, for Task B, the level options. The @insample correction runs (superseded by the
cross-fitted fix) are listed with their scores but are not eligible. One validation score
per candidate, on the scale of the pooled-validation rule (eval-protocol: total absolute error over
the main-scored bins of val1 + val2, models fitted on train_tune; Task B on counts divided by the
training median, held-out sites, all folds):
  learned model   the recorded total divided by its number of training seeds (the per-seed mean)
  seed ensemble   its own error from scripts/val_ensembles.py where computed (retrained on
                  train_tune); otherwise the per-seed mean, an UPPER bound (|mean| <= mean |.|), so
                  such an ensemble is only listed, flagged, and is not computed because its
                  per-seed error is far from the best (the computed ensemble gains are listed)
  route_A         its recorded validation error (results/tables/route_taskA.csv)
  stack           the CROSS-WINDOW error (results/tables/stack_val_taskC.csv: weights fitted on one
                  validation window, scored on the other); its in-sample error is not used
  baselines       their recorded error (one fit)
Task B is chosen in two parts:
  shape   global profile vs IGNNK variants (and their ensembles), per-seed pooled normalised
          validation error (scripts/combine_task_b.py's numbers, recomputed here)
  level   road class vs level regression vs volume-weighted level regression: the global
          profile fitted on train_tune with each level (regressions fitted on the train_tune
          medians / volumes of the fold), pooled normalised validation error; the raw validation
          WAPE is listed too
The final Task B model is the chosen shape with the chosen level (its run: the shape's run with a
road-class level, else the combo_B_<shape>_x_level_<reg|regw> run).
Ties within 0.1 % go to the simpler candidate (baseline < learned < ensemble < route / stack).
Writes results/tables/final_models.csv: every candidate with its validation score, test numbers
(for information only), chosen (by validation) and best_on_test; one row per task with
component = "final".
"""
import json
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import evaluate as E  # noqa: E402
from src import splits as S  # noqa: E402
from src.baselines.new_sites import GlobalProfile  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import RUNS_DIR  # noqa: E402
from src.models.level import LevelRegression, training_volume  # noqa: E402
from src.models.select import TIE_TOL, Runner  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
LB = TAB / "leaderboard.csv"
SIMPLE = {"baseline": 0, "learned": 1, "ensemble": 2, "combination": 3}


def cfg_of(run: str) -> dict:
    p = RUNS_DIR / run / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def metrics_of(run: str, task: str) -> dict:
    return json.loads((RUNS_DIR / run / "metrics.json").read_text())[f"{task}_test"]


def n_seeds(task: str, cfg: dict) -> int:
    if cfg.get("train_seeds"):
        return len(cfg["train_seeds"])
    return len(cfg.get("seeds") or [0]) if task == "C" else 1


def kind_of(model: str) -> str:
    if model.startswith("baseline_"):
        return "baseline"
    if model.startswith("combo_") or model == "model_A_route":
        return "combination"
    return "ensemble" if "_ens@" in model or model.endswith("_ens") else "learned"


def short(model: str, task: str) -> str:
    for p in (f"baseline_{task}_", f"model_{task}_", f"combo_{task}_"):
        if model.startswith(p):
            return model[len(p):]
    return model


def choose(df: pd.DataFrame) -> pd.DataFrame:
    """chosen = lowest val_score; within TIE_TOL the simplest kind."""
    ok = df["val_score"].notna()
    best = df.loc[ok, "val_score"].min()
    tied = df[ok & (df["val_score"] <= best * (1 + TIE_TOL))]
    pick = tied.assign(_k=tied["kind"].map(SIMPLE)).sort_values(["_k", "val_score"]).index[0]
    df["chosen"] = df.index == pick
    return df


# ------------------------------------------------------------------ Tasks A and C
def candidates(task: str) -> pd.DataFrame:
    lb = pd.read_csv(LB)
    lb = lb[(lb["task"] == task) & (lb["split"] == "test") & ~lb["model"].str.startswith("smoke")]
    ens = TAB / f"val_ensembles_task{task}.csv"
    ens = pd.read_csv(ens).set_index("model") if ens.exists() else pd.DataFrame()
    rows = []
    for _, r in lb.iterrows():
        m, cfg, kind = r["model"], cfg_of(r["run"]), kind_of(r["model"])
        h = metrics_of(r["run"], task)
        test = h.get("WAPE_seed_mean", h["WAPE"]) if task == "A" else h["WAPE"]
        name = short(m, task)
        row = {"task": task, "component": "model", "candidate": name, "run": r["run"], "kind": kind,
               "test_WAPE": test}
        if kind == "baseline":
            row.update(val_score=cfg.get("val_pooled_abs_error"), val_note="recorded (one fit)")
        elif kind == "learned":
            row.update(val_score=cfg["val_pooled_abs_error"] / n_seeds(task, cfg),
                       val_note=f"recorded total / {n_seeds(task, cfg)} training seeds")
        elif kind == "ensemble":
            base = name.replace("_ens@", "@")
            if base in ens.index:
                row.update(val_score=float(ens.loc[base, "val_ensemble"]), val_note="ensemble, retrained on train_tune")
            else:
                row.update(val_score=cfg["val_pooled_abs_error"] / n_seeds(task, cfg),
                           val_note="UPPER bound (per-seed mean; ensemble not computed)")
        elif name == "route":
            row.update(val_score=cfg["val_pooled_abs_error"], val_note=f"recorded (tau = {cfg['tau_min']} min)")
        elif name.startswith("stack"):
            sv = pd.read_csv(TAB / "stack_val_taskC.csv").set_index("stack")
            key = "members5" if name.endswith("@members5") else "members7"
            row.update(val_score=float(sv.loc[key, "val_cross_window"]),
                       val_note="cross-window (weights fitted on one validation window, scored on the other)")
        rows.append(row)
    df = pd.DataFrame(rows)
    # Task A: the learned and routed models; Task C: learned models, ensembles and stacks. Baselines
    # are listed for reference. Runs relabelled @insample (the chunk 8b correction runs, superseded
    # by the cross-fitted fix of chunk 8c) are listed but not eligible.
    df["eligible"] = (df["kind"] != "baseline") & ~df["candidate"].str.endswith("@insample")
    el = df[df["eligible"]].copy()
    el = choose(el)
    df["chosen"] = False
    df.loc[el.index, "chosen"] = el["chosen"]
    df["best_on_test"] = False
    df.loc[df[df["eligible"]]["test_WAPE"].idxmin(), "best_on_test"] = True
    return df


# ------------------------------------------------------------------ Task B
def task_b(d) -> pd.DataFrame:
    R = Runner(d, "B")
    tm = E.train_median(d)
    rows = []
    # level: global-profile shape x each level, fitted on train_tune
    tot = {k: [0.0, 0.0, 0.0, 0.0] for k in ("road class", "regression", "regression (volume-weighted)")}
    for w in S.VAL_WINDOWS:
        parts = {k: [] for k in tot}
        for f in R.keys():
            inp, F, rws = R.ctx(w, f)
            gp = GlobalProfile().fit(inp, F, "train_tune")
            p = gp.predict(inp, F, rws, fold=f)
            ids = sorted(p["approach_id"].unique())
            rc = pd.Series(gp.borrowed_scale(ids), index=ids)
            lv = LevelRegression().fit(inp["approaches"], F.median)
            lw = LevelRegression(weighted=True).fit(inp["approaches"], F.median,
                                                    volumes=training_volume(inp, "train_tune"))
            lev = {"road class": rc, "regression": pd.Series(lv.predict(inp["approaches"], ids), index=ids),
                   "regression (volume-weighted)": pd.Series(lw.predict(inp["approaches"], ids), index=ids)}
            for k, L in lev.items():
                q = p.copy()
                q["y_hat"] = q["y_hat"] * (L / rc).reindex(q["approach_id"]).to_numpy()
                parts[k].append(q)
        req = E._required(d, "B", w)
        req = req[req["in_main"] & (req["subset"] == "held_out_site")]
        for k in tot:
            q = pd.concat(parts[k], ignore_index=True)
            e, y = R.pooled(q, w)
            j = req.merge(q[["fold", "approach_id", "bin", "y_hat"]].astype({"fold": int}),
                          on=["fold", "approach_id", "bin"], how="left")
            tot[k][0] += e
            tot[k][1] += y
            tot[k][2] += float((j["y_hat"] - j["y"]).abs().sum())
            tot[k][3] += float(j["y"].sum())
    combo = {"road class": "baseline_B_global_profile", "regression": "combo_B_global_profile_x_level_reg",
             "regression (volume-weighted)": "combo_B_global_profile_x_level_regw"}
    for k, (e, y, er, yr) in tot.items():
        run = E.find_run(combo[k])
        h = metrics_of(run.name, "B")
        rows.append({"task": "B", "component": "level", "candidate": k, "run": run.name,
                     "kind": "baseline" if k == "road class" else "learned", "val_score": e,
                     "val_WAPE": e / y, "val_WAPE_raw": er / yr,
                     "val_note": "global profile (train_tune) x this level; normalised pooled error",
                     "test_WAPE": h["WAPE"], "test_WAPE_norm": h["WAPE_norm"],
                     "test_WAPE_oracle": h["WAPE_oracle_scale"], "eligible": True})
    # shape: global profile (its normalised validation error with the road-class level) vs IGNNK
    rows.append({"task": "B", "component": "shape", "candidate": "global_profile",
                 "run": E.find_run("baseline_B_global_profile").name, "kind": "baseline",
                 "val_score": tot["road class"][0], "val_note": "fitted on train_tune; normalised pooled error"})
    ens = TAB / "val_ensembles_taskB.csv"
    ens = pd.read_csv(ens).set_index("model") if ens.exists() else pd.DataFrame()
    for name in ("ignnk_dist@wape", "ignnk_uniform@wape"):
        try:
            run = E.find_run(f"model_B_{name}")
        except FileNotFoundError:
            continue
        cfg = cfg_of(run.name)
        n = n_seeds("B", cfg)
        rows.append({"task": "B", "component": "shape", "candidate": name, "run": run.name, "kind": "learned",
                     "val_score": cfg["val_pooled_abs_error"] / n, "val_note": f"recorded total / {n} training seeds"})
        e_name = name.replace("@", "_ens@")
        if name in ens.index:
            rows.append({"task": "B", "component": "shape", "candidate": e_name,
                         "run": E.find_run(f"model_B_{e_name}").name, "kind": "ensemble",
                         "val_score": float(ens.loc[name, "val_ensemble"]),
                         "val_note": "ensemble, retrained on train_tune"})
    df = pd.DataFrame(rows)
    for i, r in df[df["component"] == "shape"].iterrows():
        h = metrics_of(r["run"], "B")
        df.loc[i, ["test_WAPE", "test_WAPE_norm", "test_WAPE_oracle", "eligible"]] = [
            h["WAPE"], h["WAPE_norm"], h["WAPE_oracle_scale"], True]
    out = []
    for comp, g in df.groupby("component", sort=False):
        g = choose(g.copy())
        key = "test_WAPE_oracle" if comp == "shape" else "test_WAPE_norm"
        g["best_on_test"] = g.index == g[key].idxmin()
        out.append(g)
    return pd.concat(out)


def final_b(df: pd.DataFrame) -> dict:
    shape = df[(df["component"] == "shape") & df["chosen"]].iloc[0]
    level = df[(df["component"] == "level") & df["chosen"]].iloc[0]
    sname = shape["candidate"].split("@")[0]
    if level["candidate"] == "road class":
        run = shape["run"]
        name = shape["candidate"]
    else:
        suffix = "reg" if level["candidate"] == "regression" else "regw"
        name = f"combo_B_{sname}_x_level_{suffix}"
        try:
            run = E.find_run(name).name
        except FileNotFoundError:
            run = None
    return {"task": "B", "component": "final", "candidate": name, "run": run, "kind": "combination",
            "val_note": f"shape {shape['candidate']} x level {level['candidate']}"}


def main():
    warnings.simplefilter("ignore")
    d = load_pilot()
    parts = [candidates("A"), task_b(d), candidates("C")]
    rows = []
    for t, df in zip("ABC", parts):
        if t == "B":
            rows.append(final_b(df))
        else:
            c = df[df["chosen"]].iloc[0]
            rows.append({"task": t, "component": "final", "candidate": c["candidate"], "run": c["run"],
                         "kind": c["kind"], "val_score": c["val_score"], "test_WAPE": c["test_WAPE"],
                         "val_note": c["val_note"]})
    F = pd.concat(parts + [pd.DataFrame(rows)], ignore_index=True)
    cols = ["task", "component", "candidate", "kind", "val_score", "val_WAPE", "val_WAPE_raw", "val_note",
            "test_WAPE", "test_WAPE_norm", "test_WAPE_oracle", "eligible", "chosen", "best_on_test", "run"]
    F = F[[c for c in cols if c in F.columns]]
    F.to_csv(TAB / "final_models.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 230)
    for t in "ABC":
        g = F[(F["task"] == t) & (F["component"] != "final")]
        g = g.sort_values(["component", "val_score"])
        print(f"\nTask {t} (validation score: lower is better; test for information only)")
        show = ["component", "candidate", "kind", "val_score", "val_WAPE", "val_WAPE_raw", "test_WAPE", "test_WAPE_norm",
                "test_WAPE_oracle", "chosen", "best_on_test", "val_note"]
        print(g[[c for c in show if c in g.columns]].head(14).to_string(index=False))
    print("\nFinal models")
    print(F[F["component"] == "final"][["task", "candidate", "run", "val_note"]].to_string(index=False))


if __name__ == "__main__":
    main()
