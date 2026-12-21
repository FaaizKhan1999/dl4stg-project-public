"""Task B report: learned models and combinations next to the baselines.

    python scripts/report_task_b.py [--n 2000]

Writes (latest run of each name; learned models: per-training-seed mean +- std over the training
seeds, the *_ens run averages their predictions):
    results/tables/models_taskB.csv            raw, normalised and oracle-scale WAPE, MAE, RMSE,
                                               MAPE (held-out sites, pooled over the 8 folds) and
                                               6808-NS (the real new camera) separately
    results/tables/models_taskB_breakdowns.csv per site: WAPE, WAPE_norm, WAPE_oracle_scale
    results/tables/combination_taskB.csv       2 x 3: shape (global profile, best IGNNK) x level
                                               (road class, regression, volume-weighted regression)
    results/tables/significance_taskB.csv      every model / combination vs the global profile:
                                               paired day-block bootstrap of WAPE (raw, norm, oracle)
    results/tables/ablation_taskB.csv          ignnk_dist vs ignnk_uniform (proximity), same CI
    results/tables/level_summary_taskB.csv     level errors of road class / regression / weighted
Run scripts/combine_task_b.py first (level regression, combinations).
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
from src.evaluate import find_run, paired_bootstrap  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
BASELINES = ["global_profile", "idw", "corridor", "gp_kriging"]
LEARNED = ["ignnk_dist@wape", "ignnk_uniform@wape", "ignnk_dist_ens@wape", "ignnk_uniform_ens@wape", "mlp@huber"]
COMBOS = [f"combo_B_{s}_x_level_{k}" for k in ("reg", "regw") for s in ("global_profile", "ignnk_dist", "ignnk_uniform")]
METRICS = ["WAPE", "WAPE_norm", "WAPE_oracle_scale", "MAE", "MAE_norm", "MAE_oracle_scale", "RMSE", "MAPE"]
NC = {"WAPE_new_camera_6808-NS": "WAPE 6808-NS", "WAPE_oracle_scale_new_camera_6808-NS": "WAPE oracle 6808-NS",
      "MAE_new_camera_6808-NS": "MAE 6808-NS"}
SCALES = ["raw", "norm", "oracle"]


def run_name(name: str) -> str:
    if name in BASELINES:
        return f"baseline_B_{name}"
    if name.startswith("combo_"):
        return name
    return f"model_B_{name}"


def latest(name: str):
    try:
        return find_run(run_name(name))
    except FileNotFoundError:
        return None


def row(name: str, run: Path) -> dict:
    h = json.loads((run / "metrics.json").read_text())["B_test"]
    r = {"name": name, "run": run.name, "kind": "baseline" if name in BASELINES else
         "combination" if name.startswith("combo_") else "learned", "n_seeds": h.get("n_seeds", 1)}
    for m in METRICS:
        r[m] = h.get(m, np.nan)
        r[m + "_std"] = h.get(f"{m}_seed_std", np.nan)
    for k, lab in NC.items():
        r[lab] = h.get(k, np.nan)
    return r


def site_rows(name: str, run: Path) -> pd.DataFrame:
    b = pd.read_csv(run / "breakdowns.csv")
    b = b[(b["table"] == "breakdowns") & (b["variant"] == "main") & (b["group"] == "pooled")
          & (b["by"] == "site")]
    b = b[["subset", "level", "n", "WAPE", "WAPE_norm", "WAPE_oracle_scale", "MAE"]].rename(columns={"level": "site"})
    return b.assign(name=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    pd.set_option("display.width", 220)
    names = [n for n in BASELINES + LEARNED + COMBOS if latest(n) is not None]
    runs = {n: latest(n) for n in names}

    # ---------------------------------------------------------------- comparison table
    t = pd.DataFrame([row(n, runs[n]) for n in names])
    t.to_csv(TAB / "models_taskB.csv", index=False, float_format="%.4g")
    show = t.set_index("name")
    cell = lambda m: [f"{v:.4f}" + (f" ± {s:.4f}" if np.isfinite(s) else "") for v, s in zip(show[m], show[m + "_std"])]
    print("Task B test, held-out sites pooled over the 8 folds (learned: mean ± std over training seeds)")
    print(pd.DataFrame({"WAPE": cell("WAPE"), "WAPE_norm": cell("WAPE_norm"),
                        "WAPE oracle-scale": cell("WAPE_oracle_scale")}, index=show.index).to_string())
    print(show[["MAE", "MAE_norm", "RMSE", "MAPE"]].round(3).to_string())
    print("\n6808-NS (real new camera; no training median, so no normalised score)")
    print(show[list(NC.values())].round(4).to_string())
    pd.concat([site_rows(n, runs[n]) for n in names], ignore_index=True).to_csv(
        TAB / "models_taskB_breakdowns.csv", index=False, float_format="%.4g")

    # ---------------------------------------------------------------- 2 x 2
    ch = json.loads((TAB / "combination_choice_taskB.json").read_text()) \
        if (TAB / "combination_choice_taskB.json").exists() else {}
    best = (ch.get("best_ignnk") or "ignnk_dist@wape")
    bshape = best.split("@")[0]
    cells = [("global profile", "road class", "global_profile"),
             ("global profile", "regression", "combo_B_global_profile_x_level_reg"),
             ("global profile", "regression (volume-weighted)", "combo_B_global_profile_x_level_regw"),
             (f"IGNNK ({bshape})", "road class", best),
             (f"IGNNK ({bshape})", "regression", f"combo_B_{bshape}_x_level_reg"),
             (f"IGNNK ({bshape})", "regression (volume-weighted)", f"combo_B_{bshape}_x_level_regw")]
    two = pd.DataFrame([{"shape": s, "level": lv, "name": n, **{k: show.loc[n, k] for k in
                         ["WAPE", "WAPE_std", "WAPE_norm", "WAPE_norm_std", "WAPE_oracle_scale",
                          "WAPE 6808-NS"]}} for s, lv, n in cells if n in show.index])
    two.to_csv(TAB / "combination_taskB.csv", index=False, float_format="%.4g")
    if len(two):
        print(f"\nshape x level combination (final shape by validation: {ch.get('final_shape')})")
        for m in ["WAPE", "WAPE_norm", "WAPE_oracle_scale", "WAPE 6808-NS"]:
            print(f"  {m}\n" + two.pivot(index="shape", columns="level", values=m).round(4).to_string())

    # ---------------------------------------------------------------- significance and ablation
    sig = []
    for n in names:
        if n == "global_profile":
            continue
        for sc in SCALES:
            r = paired_bootstrap(runs[n], runs["global_profile"], "B", n=args.n, data=d, scale=sc)
            sig.append(r.assign(model=n, baseline="global_profile", scale=sc))
    sig = pd.concat(sig, ignore_index=True)
    sig["verdict"] = np.where(sig["ci_hi"] < 0, "model better", np.where(sig["ci_lo"] > 0, "baseline better",
                                                                         "not significant"))
    cols = ["model", "baseline", "scale", "WAPE_a", "WAPE_b", "diff", "ci_lo", "ci_hi", "p_a_better", "verdict",
            "n_days", "n_bins", "run_a", "run_b"]
    sig = sig[cols].rename(columns={"WAPE_a": "WAPE_model", "WAPE_b": "WAPE_baseline", "p_a_better": "p_model_better"})
    sig.to_csv(TAB / "significance_taskB.csv", index=False, float_format="%.5g")
    print(f"\nWAPE(model) - WAPE(global profile), 95 % day-block bootstrap CI ({args.n} resamples), pooled over folds")
    print(sig.assign(cell=[f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for v, lo, hi in zip(sig["diff"], sig["ci_lo"], sig["ci_hi"])])
          .pivot(index="model", columns="scale", values="cell")[SCALES].to_string())
    if "ignnk_dist@wape" in runs and "ignnk_uniform@wape" in runs:
        ab = pd.concat([paired_bootstrap(runs["ignnk_dist@wape"], runs["ignnk_uniform@wape"], "B", n=args.n,
                                         data=d, scale=sc).assign(scale=sc) for sc in SCALES], ignore_index=True)
        ab = ab.rename(columns={"WAPE_a": "WAPE_dist", "WAPE_b": "WAPE_uniform", "diff": "gain",
                                "p_a_better": "p_dist_better"})
        ab.insert(0, "ablation", "proximity (ignnk_dist vs ignnk_uniform)")
        ab.to_csv(TAB / "ablation_taskB.csv", index=False, float_format="%.5g")
        print("\nIGNNK ablation, WAPE(dist) - WAPE(uniform) (negative = proximity helps)")
        print(ab[["scale", "WAPE_dist", "WAPE_uniform", "gain", "ci_lo", "ci_hi"]].to_string(
            index=False, float_format=lambda v: f"{v:+.4f}"))

    # ---------------------------------------------------------------- levels
    p = TAB / "level_regression_taskB.csv"
    if p.exists():
        L = pd.read_csv(p)
        held = L[L["subset"] == "held_out_site"]
        print("\nLevel per held-out approach (truth: training median; reg = regression, regw = volume-weighted)")
        print(held[["fold", "approach_id", "choice", "choice_w", "true_level", "level_road_class", "level_regression",
                    "level_regression_w", "abs_log_err_rc", "abs_log_err_reg", "abs_log_err_regw", "ratio_rc",
                    "ratio_reg", "ratio_regw"]].round(3).to_string(index=False))
        ks = ["rc", "reg", "regw"]
        v = held["true_level"]
        summ = pd.DataFrame({
            "mean |log err|": [held[f"abs_log_err_{k}"].mean() for k in ks],
            "median |log err|": [held[f"abs_log_err_{k}"].median() for k in ks],
            "median ratio": [held[f"ratio_{k}"].median() for k in ks],
            # level error in counts per bin, as raw WAPE weighs it: sum |level - true| / sum true
            "volume-weighted |ratio - 1|": [(np.abs(held[f"ratio_{k}"] - 1) * v).sum() / v.sum() for k in ks],
            "closer than road class": [np.nan] + [int((held[f"abs_log_err_{k}"] < held["abs_log_err_rc"]).sum())
                                                  for k in ks[1:]]},
            index=["road class", "regression", "regression (volume-weighted)"])
        summ.to_csv(TAB / "level_summary_taskB.csv", float_format="%.4g")
        print(summ.round(3).to_string())
        print(f"({len(held)} held-out approaches)")
        nc = L[L["subset"] == "new_camera"]
        print("\n6808-NS level per fold (truth: test median of main-scored bins)")
        print(nc[["fold", "choice", "choice_w", "true_level", "level_road_class", "level_regression",
                  "level_regression_w", "ratio_rc", "ratio_reg", "ratio_regw"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
