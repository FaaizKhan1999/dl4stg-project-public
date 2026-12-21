"""Task B: level regression and shape x level combinations.

    python scripts/combine_task_b.py [--ignnk ignnk_dist@wape ignnk_uniform@wape]

1. Level regression (src.models.level) per fold, fitted on the fold's training approaches
   (training-period medians of the visible target approaches; nested leave-one-site-out
   selection), predicting the fold's held-out approaches and 6808-NS. Next to it the road-class
   level the baselines use (GlobalProfile.borrowed_scale). Truth, evaluation side only: the
   approach's training median (evaluate.train_median); 6808-NS has none, so its truth is the
   median of its main-scored test bins. Next to it the volume-weighted level regression
   (LevelRegression(weighted=True): each training approach weighted by its training-period volume,
   src.models.level.training_volume, in the fit and in the leave-one-site-out selection).
   -> results/tables/level_regression_taskB.csv
2. Shapes: the global profile and the best IGNNK (the variant with the lowest pooled validation
   error per training seed: the run's total divided by its number of training seeds); the shape used for the final combination is the one of the two with the lower pooled
   validation error (global profile: refitted per fold on train_tune, as in tuning).
   -> results/tables/combination_choice_taskB.json
3. Combinations: prediction = shape's prediction / road-class level x regression level, per
   fold and approach (the shape's normalised daily profile times the new level). Saved as runs
   combo_B_<shape>_x_level_reg and combo_B_<shape>_x_level_regw (volume-weighted) (IGNNK: one
   per training seed, headline = per-seed mean). The shape x road-class cells are the shape's
   own runs.
"""
import argparse
import json
import sys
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
from src.evaluate import (find_run, mean_over_seeds, prediction_rows, rebuild_leaderboard,  # noqa: E402
                          save_run, score, train_median)
from src.models.level import CANDIDATES, LevelRegression, training_volume  # noqa: E402
from src.models.select import Runner  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
IGNNK = ["ignnk_dist@wape", "ignnk_uniform@wape"]


def global_val_error(d) -> float:
    R = Runner(d, "B")
    tot = 0.0
    for w in S.VAL_WINDOWS:
        parts = []
        for f in R.keys():
            inp, F, rows = R.ctx(w, f)
            parts.append(GlobalProfile().fit(inp, F, "train_tune").predict(inp, F, rows, fold=f))
        tot += R.pooled(pd.concat(parts, ignore_index=True), w)[0]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ignnk", nargs="+", default=IGNNK)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    tm = train_median(d)
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "test") & c["observed"].astype(bool) & ~c["dark"] & ~c["low_light"]]
    nc_true = float(c.loc[c["approach_id"] == S.NEW_CAMERA, "count"].median())

    # ---------------------------------------------------------------- 1. levels per fold
    lev, rows = [], {}
    for f in S.load_folds():
        inp = S.model_inputs(d, "B", fold=f.fold)
        F = build_features(inp, "train")
        lv = LevelRegression().fit(inp["approaches"], F.median)
        lw = LevelRegression(weighted=True).fit(inp["approaches"], F.median, volumes=training_volume(inp, "train"))
        gp = GlobalProfile().fit(inp, F, "train")
        r = prediction_rows(d, "B", "test", fold=f.fold)
        ids = sorted(r["approach_id"].unique())
        for a, reg, regw, rc in zip(ids, lv.predict(inp["approaches"], ids), lw.predict(inp["approaches"], ids),
                                    gp.borrowed_scale(ids)):
            nc = a == S.NEW_CAMERA
            true = nc_true if nc else tm.get(a, np.nan)
            lev.append({"fold": f.fold, "approach_id": a,
                        "subset": "new_camera" if nc else ("held_out_site" if a in f.scored else "held_out_other"),
                        "choice": lv.choice, **{f"cv_{k}": round(v, 4) for k, v in lv.cv.items()},
                        "choice_w": lw.choice, **{f"cvw_{k}": round(v, 4) for k, v in lw.cv.items()},
                        "n_train_approaches": len(lv.train_ids),
                        "level_road_class": rc, "level_regression": reg, "level_regression_w": regw,
                        "true_level": true, "true_level_source": "test median (main bins)" if nc else "training median"})
    L = pd.DataFrame(lev)
    for k, col in [("rc", "level_road_class"), ("reg", "level_regression"), ("regw", "level_regression_w")]:
        L[f"abs_log_err_{k}"] = np.abs(np.log(L[col] / L["true_level"]))
        L[f"ratio_{k}"] = L[col] / L["true_level"]
    key = pd.MultiIndex.from_frame(L[["fold", "approach_id"]])
    factors = {suffix: pd.Series((L[col] / L["level_road_class"]).to_numpy(), index=key)
               for suffix, col in [("reg", "level_regression"), ("regw", "level_regression_w")]}
    L = L[L["subset"] != "held_out_other"].reset_index(drop=True)
    L.to_csv(TAB / "level_regression_taskB.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 2. shape choice
    val = {}
    for m in args.ignnk:
        try:
            cfg = json.loads((find_run(f"model_B_{m}") / "config.json").read_text())
            # the run's total is summed over its training seeds; per seed, comparable to one fit
            val[m] = cfg["val_pooled_abs_error"] / len(cfg.get("train_seeds") or cfg.get("seeds") or [0])
        except FileNotFoundError:
            print(f"(no run for {m})")
    best_ignnk = min(val, key=val.get) if val else None
    val["global_profile"] = global_val_error(d)
    shape = "global_profile" if best_ignnk is None or val["global_profile"] <= val[best_ignnk] else best_ignnk
    choice = {"val_pooled_abs_error": val, "best_ignnk": best_ignnk, "final_shape": shape,
              "final": f"combo_B_{shape.split('@')[0]}_x_level_reg",
              "rule": "lowest pooled validation error per training seed (val1 + val2, all folds, normalised counts)",
              "level_candidates": [n for n, _ in CANDIDATES]}
    (TAB / "combination_choice_taskB.json").write_text(json.dumps(choice, indent=2))
    print(json.dumps(choice, indent=2))

    # ---------------------------------------------------------------- 3. combinations
    shapes = {"global_profile": "baseline_B_global_profile"}
    if best_ignnk:
        shapes[best_ignnk.split("@")[0]] = f"model_B_{best_ignnk}"
    for (name, src), (suffix, factor) in [(s, f) for s in shapes.items() for f in factors.items()]:
        run = find_run(src)
        p = pd.read_parquet(run / "predictions.parquet")
        f = factor.reindex(pd.MultiIndex.from_frame(p[["fold", "approach_id"]].astype({"fold": int})))
        if f.isna().any():
            raise ValueError(f"{name}: no level for {int(f.isna().sum())} rows")
        p["y_hat"] = p["y_hat"] * f.to_numpy()
        lvl = ("src.models.level.LevelRegression per fold (nested leave-one-site-out choice)" if suffix == "reg" else
               "src.models.level.LevelRegression(weighted=True) per fold: training-volume weights in the fit and "
               "in the nested leave-one-site-out choice")
        if "train_seed" in p and p["train_seed"].notna().any():
            seeds = sorted(p["train_seed"].dropna().unique())
            per = [score(p[p["train_seed"] == s].drop(columns="train_seed"), d, "B", "test") for s in seeds]
            res = mean_over_seeds(per, [int(s) for s in seeds])
        else:
            res = score(p, d, "B", "test")
        cfg = {"task": "B", "model": f"{name} x level regression" + (" (volume-weighted)" if suffix == "regw" else ""),
               "shape_run": run.name, "level": lvl,
               "prediction": "shape prediction / road-class level x regression level, per fold and approach",
               "headline": "per-seed mean +- std (*_seed_std)" if "n_seeds" in res["headline"] else "as scored"}
        out = save_run(f"combo_B_{name}_x_level_{suffix}", p, res, cfg)
        h = res["headline"]
        print(f"{out.name}: WAPE {h['WAPE']} WAPE_norm {h['WAPE_norm']} oracle {h['WAPE_oracle_scale']}")
    rebuild_leaderboard()


if __name__ == "__main__":
    main()
