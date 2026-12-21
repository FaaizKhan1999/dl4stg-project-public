"""Cross-task summary tables and the final models' breakdowns (test period).

    python scripts/summary_tables.py [--n 2000]

Needs results/tables/final_models.csv (scripts/final_models.py). Every difference is
WAPE(first) - WAPE(second) with a 95 % paired day-block bootstrap CI (src.evaluate.paired_bootstrap,
n resamples, seed 0); learned runs are scored as in their headline (per-training-seed mean).
  summary_main.csv         per task: best baseline (lowest validation error among the baselines)
                           vs the final model; Task A all / short / long gaps, Task B raw,
                           normalised and oracle-scale WAPE, Task C pooled and per horizon;
                           relative improvement = (baseline - final) / baseline
  summary_spatial.csv      every spatial ablation: with - without spatial information
  summary_ingredients.csv  the steps that made the gain (Task C and Task A), each step against the
                           previous one
  breakdowns_final_A.csv   final model and best baseline by gap length, neighbours observed,
                           hour, site
  breakdowns_final_B.csv   per held-out approach (WAPE = WAPE_norm for one approach, oracle-scale
                           WAPE, and the level each model predicts: median prediction vs median
                           truth over the approach's main-scored test bins) and 6808-NS (pooled
                           over the 8 folds; n per fold)
  breakdowns_final_C.csv   per horizon, window completeness, hour, site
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

from src.data.load import load_pilot  # noqa: E402
from src import evaluate as E  # noqa: E402
from src import splits as S  # noqa: E402
from src.evaluate import RUNS_DIR, find_run, paired_bootstrap  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
GROUP = {"A": {"pooled": "all", "short": "short (<75 min)", "long": "long (>=75 min)"},
         "B": {"pooled": "pooled"},
         "C": {"pooled": "pooled", "horizon=1": "15 min", "horizon=2": "30 min", "horizon=4": "60 min"}}
# (task, representation, comparison, with, without, note)
SPATIAL = [
    ("C", "graph", "Graph WaveNet: movements vs no graph", "model_C_gwn_movements@wape", "model_C_gwn_none@wape", ""),
    ("C", "graph", "Graph WaveNet: movements + adaptive vs no graph", "model_C_gwn_full@wape", "model_C_gwn_none@wape", ""),
    ("C", "grid", "ConvLSTM v1: 3x3 vs 1x1", "model_C_convlstm_3x3@huber", "model_C_convlstm_1x1@huber",
     "Huber loss (v1 has no WAPE-loss runs)"),
    ("C", "grid", "ConvLSTM v2: 3x3 vs 1x1", "model_C_convlstm2_3x3@wape", "model_C_convlstm2_1x1@wape", ""),
    ("A", "graph", "GRIN: movements vs no graph", "model_A_grin_movements@wape", "model_A_grin_none@wape", ""),
    ("A", "grid", "U-Net v1: 3x3 vs 1x1", "model_A_unet_3x3@wape", "model_A_unet_1x1@wape", ""),
    ("A", "grid", "U-Net v2 (hybrid correction): 3x3 vs 1x1", "model_A_unet2_corr_3x3@wape",
     "model_A_unet2_corr_1x1@wape", ""),
    ("A", "grid", "3-D U-Net: k = 3 vs k = 1", "model_A_unet3d_3@wape", "model_A_unet3d_1@wape",
     "not fully tuned (k = 3 stopped at the 15-minute limit in tuning)"),
    ("B", "graph", "IGNNK: distance x heading graph vs uniform", "model_B_ignnk_dist@wape",
     "model_B_ignnk_uniform@wape", ""),
]
INGREDIENTS = {
    "C": [("ridge AR (squared error)", "baseline_C_pooled_ridge_ar"),
          ("ridge AR, absolute error (ridge_ar_l1): loss", "baseline_C_ridge_ar_l1"),
          ("pooled TCN, Huber loss", "model_C_tcn@huber"),
          ("pooled TCN, WAPE loss: loss", "model_C_tcn@wape"),
          ("TCN correction of ridge_ar_l1 (tcn_corr): correction", "model_C_tcn_corr@wape"),
          ("stack (7 members)", "combo_C_stack")],
    "A": [("hybrid (interp short / low-rank long)", "baseline_A_hybrid_interp_lowrank"),
          ("GRIN, no graph (grin_none)", "model_A_grin_none@wape"),
          ("GRIN hybrid correction (grin_none_corr)", "model_A_grin_none_corr@wape"),
          ("route_A (interp < tau, GRIN-corr ensemble >= tau)", "model_A_route")],
}


def verdict(lo, hi, neg="helps", pos="hurts"):
    return neg if hi < 0 else pos if lo > 0 else "neutral"


def boot(a, b, task, d, n, scale="raw") -> pd.DataFrame:
    r = paired_bootstrap(a, b, task, n=n, data=d, scale=scale)
    r["group"] = r["group"].map(GROUP[task]).fillna(r["group"])
    return r


def best_baseline(task: str) -> str:
    """The baseline with the lowest recorded pooled validation error (one fit each)."""
    lb = pd.read_csv(TAB / "leaderboard.csv")
    lb = lb[(lb["task"] == task) & (lb["split"] == "test") & lb["model"].str.startswith(f"baseline_{task}_")]
    v = {}
    for _, r in lb.iterrows():
        c = json.loads((RUNS_DIR / r["run"] / "config.json").read_text())
        if c.get("val_pooled_abs_error") is not None:
            v[r["model"]] = c["val_pooled_abs_error"]
    return min(v, key=v.get)


def final_runs() -> dict:
    F = pd.read_csv(TAB / "final_models.csv")
    F = F[F["component"] == "final"].set_index("task")
    return {t: (F.loc[t, "candidate"], F.loc[t, "run"]) for t in F.index}


def per_level(run: str, by: str, task: str, subset=None) -> pd.DataFrame:
    """Main-variant breakdown of a saved run (src.viz.final_figs.run_breakdown)."""
    from src.viz.final_figs import run_breakdown
    return run_breakdown(run, by, task, subset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    pd.set_option("display.width", 220)
    d = load_pilot()
    fin = final_runs()

    # ---------------------------------------------------------------- main
    rows = []
    for t in "ABC":
        base = best_baseline(t)
        name, run = fin[t]
        for sc in (["raw", "norm", "oracle"] if t == "B" else ["raw"]):
            r = boot(run, base, t, d, args.n, sc)
            for _, x in r.iterrows():
                rows.append({"task": t, "metric": {"raw": "WAPE", "norm": "WAPE_norm", "oracle": "WAPE_oracle_scale"}[sc],
                             "group": x["group"], "baseline": base.split("_", 2)[2], "final_model": name,
                             "WAPE_baseline": x["WAPE_b"], "WAPE_final": x["WAPE_a"], "diff": x["diff"],
                             "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"],
                             "significant": "yes" if (x["ci_hi"] < 0 or x["ci_lo"] > 0) else "no",
                             "rel_improvement": -x["diff"] / x["WAPE_b"], "n_days": x["n_days"]})
    M = pd.DataFrame(rows)
    M.to_csv(TAB / "summary_main.csv", index=False, float_format="%.5g")
    print("summary_main")
    print(M.drop(columns=["n_days"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------------------------------------------------------------- spatial
    rows = []
    for t, rep, comp, a, b, note in SPATIAL:
        for sc in (["norm", "oracle"] if t == "B" else ["raw"]):
            r = boot(a, b, t, d, args.n, sc)
            x = r[r["group"] == GROUP[t]["pooled"]].iloc[0]
            rows.append({"task": t, "representation": rep, "comparison": comp,
                         "metric": {"raw": "WAPE", "norm": "WAPE_norm", "oracle": "WAPE_oracle_scale"}[sc],
                         "WAPE_with": x["WAPE_a"], "WAPE_without": x["WAPE_b"], "diff": x["diff"],
                         "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"],
                         "significant": "yes" if (x["ci_hi"] < 0 or x["ci_lo"] > 0) else "no",
                         "direction": verdict(x["ci_lo"], x["ci_hi"]), "note": note,
                         "run_with": find_run(a).name, "run_without": find_run(b).name})
    Sp = pd.DataFrame(rows)
    Sp.to_csv(TAB / "summary_spatial.csv", index=False, float_format="%.5g")
    print("\nsummary_spatial")
    print(Sp[["task", "representation", "comparison", "metric", "diff", "ci_lo", "ci_hi", "direction"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))

    # ---------------------------------------------------------------- ingredients
    rows = []
    for t, steps in INGREDIENTS.items():
        prev = None
        for i, (label, run) in enumerate(steps):
            if prev is None:
                r = boot(run, run, t, d, 10)
                x = r[r["group"] == GROUP[t]["pooled"]].iloc[0]
                rows.append({"task": t, "step": i, "label": label, "run": find_run(run).name, "WAPE": x["WAPE_a"],
                             "diff_vs_previous": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "significant": ""})
            else:
                r = boot(run, prev, t, d, args.n)
                x = r[r["group"] == GROUP[t]["pooled"]].iloc[0]
                rows.append({"task": t, "step": i, "label": label, "run": find_run(run).name, "WAPE": x["WAPE_a"],
                             "diff_vs_previous": x["diff"], "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"],
                             "significant": "yes" if (x["ci_hi"] < 0 or x["ci_lo"] > 0) else "no"})
            prev = run
    I = pd.DataFrame(rows)
    I.to_csv(TAB / "summary_ingredients.csv", index=False, float_format="%.5g")
    print("\nsummary_ingredients")
    print(I.drop(columns=["run"]).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    # ---------------------------------------------------------------- breakdowns of the final models
    for t, bys in {"A": ["block_len", "neighbours_observed", "hour", "site"],
                   "C": ["horizon", "window", "hour", "site"]}.items():
        base = best_baseline(t)
        name, run = fin[t]
        parts = []
        for label, rn in ((name, run), (base.split("_", 2)[2], find_run(base).name)):
            for by in bys:
                parts.append(per_level(rn, by, t).assign(model=label, by="gap_length" if by == "block_len" else by))
        Bk = pd.concat(parts, ignore_index=True)
        wide = Bk.pivot_table(index=["by", "level"], columns="model", values="WAPE").reset_index()
        wide["diff"] = wide[name] - wide[base.split("_", 2)[2]]
        Bk.to_csv(TAB / f"breakdowns_final_{t}.csv", index=False, float_format="%.5g")
        print(f"\nTask {t}: final {name} vs {base}")
        print(wide.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # Task B: per held-out approach
    base = best_baseline("B")
    name, run = fin["B"]
    parts = []
    for label, rn in ((name, run), (base.split("_", 2)[2], find_run(base).name)):
        for sub in ("held_out_site", "new_camera"):
            parts.append(per_level(rn, "approach_id", "B", sub).assign(model=label, subset=sub))
    Bb = pd.concat(parts, ignore_index=True).rename(columns={"level": "approach_id"})
    fl = pd.read_csv(TAB / "final_models.csv").query("task == 'B' and component == 'final'")["val_note"].iloc[0]
    # level per approach as each model predicts it: median of its prediction over the approach's
    # main-scored test bins (learned: seed-averaged; 6808-NS: over all folds), against the truth's
    # median over the same bins
    req = E._required(d, "B", "test")
    req = req[req["in_main"]]
    for label, rn in ((name, run), (base.split("_", 2)[2], find_run(base).name)):
        p = pd.read_parquet(RUNS_DIR / rn / "predictions.parquet")
        if "train_seed" in p and p["train_seed"].notna().any():
            p = p.groupby(["fold", "approach_id", "bin"], as_index=False)["y_hat"].mean()
        j = req.merge(p[["fold", "approach_id", "bin", "y_hat"]].astype({"fold": int}),
                      on=["fold", "approach_id", "bin"], how="left")
        med = j.groupby("approach_id").agg(true_level=("y", "median"), predicted_level=("y_hat", "median"))
        k = Bb["model"] == label
        Bb.loc[k, "true_level_test"] = Bb.loc[k, "approach_id"].map(med["true_level"]).to_numpy()
        Bb.loc[k, "predicted_level"] = Bb.loc[k, "approach_id"].map(med["predicted_level"]).to_numpy()
    Bb["level_ratio"] = Bb["predicted_level"] / Bb["true_level_test"]
    Bb["abs_log_level_error"] = np.abs(np.log(Bb["level_ratio"]))
    Bb.loc[Bb["subset"] == "new_camera", "n"] = Bb.loc[Bb["subset"] == "new_camera", "n"] / len(S.load_folds())
    Bb.to_csv(TAB / "breakdowns_final_B.csv", index=False, float_format="%.5g")
    print(f"\nTask B: final {name} ({fl}) vs {base}")
    print(Bb.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
