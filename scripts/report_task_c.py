"""Task C results: learned models next to the best baselines (test period).

    python scripts/report_task_c.py [--models mlp@wape gru@wape ... convlstm_1x1@huber]
                                    [--baselines pooled_ridge_ar ridge_ar_l1 ha_decay hist_avg]

Re-scores the saved test predictions of the latest run of each (no refitting), so baselines and
models get the same breakdowns. Learned models: one prediction per training seed (column
`seed`); every number is the per-seed mean, with the std over seeds (evaluate.mean_over_seeds).
Writes
    results/tables/models_taskC.csv             WAPE, MAE, RMSE, MAPE per horizon and pooled,
                                                with *_seed_std for the learned models
    results/tables/models_taskC_breakdowns.csv  by input-window completeness, graph neighbours
                                                observed at the origin, hour of day, site
    results/tables/spatial_gain_taskC.csv       grid vs graph: the spatial gain of each
                                                representation (3x3 vs 1x1 ConvLSTM; movements
                                                vs no graph, and full vs no graph, Graph WaveNet),
                                                WAPE-loss runs only, with its paired day-block
                                                bootstrap CI
Model names are <model>@<loss>: the latest run of that model trained with that loss.
"""
import argparse
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.load import load_pilot  # noqa: E402
from src.evaluate import WINDOW_LEVELS, find_run, mean_over_seeds, paired_bootstrap, score  # noqa: E402
from src.models.compare import print_compare  # noqa: E402

RUNS = REPO_ROOT / "results" / "runs"
TAB = REPO_ROOT / "results" / "tables"
HZ = {"pooled": "pooled", "horizon=1": "15 min", "horizon=2": "30 min", "horizon=4": "60 min"}
BY = {"window": list(WINDOW_LEVELS), "neighbours_observed": ["none", "some", "all", "no_neighbours"],
      "hour": None, "site": None}
# name@loss: the latest run of that model trained with that loss. Task C models are compared
# under the WAPE loss; the Huber runs stay in the table for reference.
WAPE_MODELS = ["mlp", "gru", "tcn", "gwn_none", "gwn_movements", "gwn_full", "convlstm2_1x1", "convlstm2_3x3"]
HUBER_MODELS = WAPE_MODELS + ["convlstm_1x1", "convlstm_3x3"]
MODELS = [f"{m}@wape" for m in WAPE_MODELS] + [f"{m}@huber" for m in HUBER_MODELS]
# (row, with, without): WAPE(with) - WAPE(without), < 0 = with is better. Both sides are trained
# with the WAPE loss, so the rows compare representations only.
SPATIAL = [("grid (ConvLSTM v2 3x3 vs 1x1)", "convlstm2_3x3@wape", "convlstm2_1x1@wape"),
           ("graph (Graph WaveNet movements vs none)", "gwn_movements@wape", "gwn_none@wape"),
           ("graph + adaptive (Graph WaveNet full vs none)", "gwn_full@wape", "gwn_none@wape"),
           ("no spatial information: grid vs graph (convlstm2_1x1 vs gwn_none)", "convlstm2_1x1@wape",
            "gwn_none@wape")]
BASELINES = ["pooled_ridge_ar", "ridge_ar_l1", "ha_decay", "hist_avg"]


def latest(name: str) -> Path:
    for kind in ("model", "baseline"):
        try:
            return find_run(f"{kind}_C_{name}", RUNS)
        except FileNotFoundError:
            pass
    raise FileNotFoundError(name)


def rescore(d, run: Path) -> tuple[dict, int]:
    p = pd.read_parquet(run / "predictions.parquet")
    seeds = sorted(p["seed"].dropna().unique()) if "seed" in p else []
    if len(seeds) > 1:
        per = [score(p[p["seed"] == s], d, "C", "test") for s in seeds]
        return mean_over_seeds(per, seeds), len(seeds)
    return score(p, d, "C", "test"), 1


def pm(v, sd, nd=4):
    return f"{v:.{nd}f}" if pd.isna(sd) else f"{v:.{nd}f} ± {sd:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--baselines", nargs="+", default=BASELINES)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    rows, brk, results = [], [], {}
    for kind, names in (("model", args.models), ("baseline", args.baselines)):
        for n in names:
            try:
                run = latest(n)
            except FileNotFoundError:
                print(f"(no run for {n})")
                continue
            res, ns = rescore(d, run)
            results[n] = res
            s = res["summary"]
            s = s[(s["variant"] == "main") & s["group"].isin(HZ) & (s["subset"] == "all")]
            for _, r in s.iterrows():
                rows.append({"name": n, "kind": kind, "loss": n.split("@")[1] if "@" in n else None,
                         "run": run.name, "n_seeds": ns,
                             "horizon": HZ[r["group"]], "n": int(r["n"]),
                             **{m: r[m] for m in ("WAPE", "MAE", "RMSE", "MAPE")},
                             "WAPE_seed_std": r.get("WAPE_seed_std"), "MAE_seed_std": r.get("MAE_seed_std")})
            b = res["breakdowns"]
            b = b[(b["variant"] == "main") & (b["group"] == "pooled") & b["by"].isin(BY)]
            cols = ["by", "level", "n", "WAPE", "MAE"] + [c for c in ("WAPE_seed_std",) if c in b]
            brk.append(b[cols].assign(name=n, kind=kind))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "models_taskC.csv", index=False, float_format="%.4g")
    b = pd.concat(brk, ignore_index=True)
    b = b[["name", "kind", "by", "level", "n", "WAPE"] + (["WAPE_seed_std"] if "WAPE_seed_std" in b else []) + ["MAE"]]
    b.to_csv(TAB / "models_taskC_breakdowns.csv", index=False, float_format="%.4g")
    names = [n for n in args.models + args.baselines if n in results]

    pd.set_option("display.width", 220)
    print("\nTest WAPE (main scored bins). Learned models: per-seed mean ± std over 3 training seeds.")
    tab = t.assign(cell=[pm(v, s) for v, s in zip(t["WAPE"], t["WAPE_seed_std"])])
    print(tab.pivot(index="name", columns="horizon", values="cell")[list(HZ.values())].reindex(names).to_string())
    for m in ("MAE", "RMSE", "MAPE"):
        print(f"\n{m}")
        print(t.pivot(index="name", columns="horizon", values=m)[list(HZ.values())].reindex(names).round(2).to_string())
    for by, levels in BY.items():
        x = b[b["by"] == by].copy()
        if by == "hour":
            x["level"] = x["level"].astype(float).astype(int)
        print(f"\nWAPE by {by}" + ("" if by in ("hour", "site") else "  (n = scored bins)"))
        w = x.pivot(index="name", columns="level", values="WAPE").reindex(names)
        if levels:
            w = w.reindex(columns=[lv for lv in levels if lv in w.columns])
        print(w.round(4 if levels else 3).to_string())
        if levels:
            print("n:", x.groupby("level")["n"].first().reindex(w.columns).astype(int).to_dict())
    sp = []
    for rep, a, b0 in SPATIAL:
        if a in results and b0 in results:
            r = paired_bootstrap(latest(a), latest(b0), "C", data=d)
            sp.append(r.assign(representation=rep, model=a, without=b0))
    if sp:
        sp = pd.concat(sp, ignore_index=True)
        sp["horizon"] = sp["group"].map(HZ)
        sp = sp[["representation", "model", "without", "horizon", "WAPE_a", "WAPE_b", "diff", "ci_lo",
                 "ci_hi", "p_a_better", "n_days", "n_bins"]].rename(
            columns={"WAPE_a": "WAPE_with", "WAPE_b": "WAPE_without", "diff": "gain",
                     "p_a_better": "p_with_better"})
        sp.to_csv(TAB / "spatial_gain_taskC.csv", index=False, float_format="%.5g")
        print("\nSpatial gain, WAPE(with) - WAPE(without) (negative = spatial information helps); "
              "95 % paired day-block bootstrap CI, per-seed means")
        print(sp.assign(cell=[f"{g:+.4f} [{lo:+.4f}, {hi:+.4f}]" for g, lo, hi in
                              zip(sp["gain"], sp["ci_lo"], sp["ci_hi"])])
              .pivot(index="representation", columns="horizon", values="cell")[list(HZ.values())]
              .reindex([x[0] for x in SPATIAL]).dropna(how="all").to_string())
    print("\nAgainst the best baseline (Table III aggregation):")
    print_compare("C", {n: results[n] for n in args.models if n in results},
                  also=["pooled_ridge_ar", "ridge_ar_l1", "ha_decay"])


if __name__ == "__main__":
    main()
