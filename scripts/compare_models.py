"""Paired day-block bootstrap: every learned model against the strongest baselines (Tasks A, C).

    python scripts/compare_models.py [--tasks C A] [--n 2000] [--seed 0]

For every learned model and training loss, <name>@<loss> = the latest run of model_<task>_<name>
trained with that loss, and its seed ensemble (<name>_ens@<loss>), scored as in the headline
(src.evaluate.paired_bootstrap: test days resampled with replacement, same scored bins):
  Task C  per-seed mean over the training seeds; against ridge AR (pooled_ridge_ar), ridge AR
          fitted on absolute error (ridge_ar_l1) and HA + decaying residual (ha_decay), pooled
          and per horizon -> results/tables/significance_taskC.csv
  Task A  mean over the 3 frozen mask seeds (within each resample) of the per-training-seed mean;
          against the hybrid (interpolation short / low-rank long), linear interpolation and
          day-scaled HA, pooled and for short (< 75 min) and long blocks
          -> results/tables/significance_taskA.csv. `designated` marks the comparison each
          baseline stands for: hybrid overall, interpolation on short gaps, day-scaled HA on long.
diff = WAPE(model) - WAPE(baseline), so a negative diff means the model is better; `verdict`
says whether the 95 % CI excludes 0.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.load import load_pilot  # noqa: E402
from src.evaluate import RUNS_DIR, find_run, paired_bootstrap  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
BASELINES = {
    "C": {"pooled_ridge_ar": "ridge AR", "ridge_ar_l1": "ridge AR (L1)", "ha_decay": "HA + residual"},
    "A": {"hybrid_interp_lowrank": "hybrid", "linear_interp": "linear interpolation",
          "day_scaled_ha": "day-scaled HA"},
}
# Task A: (baseline label, group) pairs the comparison is designed for
DESIGNATED_A = {("hybrid", "pooled"), ("hybrid", "short"), ("hybrid", "long"),
                ("linear interpolation", "short"), ("day-scaled HA", "long")}
GROUP = {"C": {"pooled": "pooled", "horizon=1": "15 min", "horizon=2": "30 min", "horizon=4": "60 min"},
         "A": {"pooled": "all", "short": "short (<75 min)", "long": "long (>=75 min)"}}


def learned_models(task: str = "C") -> list[str]:
    """name@loss for every learned model of `task` and every loss it was trained with (WAPE first)."""
    out = []
    names = sorted({p.name.split("_", 1)[1] for p in RUNS_DIR.glob(f"*_model_{task}_*")})
    for n in names:
        runs = sorted(p for p in RUNS_DIR.glob(f"*_{n}") if p.name.split("_", 1)[1] == n)
        losses = {json.loads((r / "config.json").read_text()).get("hyperparameters", {}).get("loss")
                  for r in runs} - {None}
        m = n.removeprefix(f"model_{task}_")
        out += [f"{m}@{x}" for x in sorted(losses, key=lambda x: (x != "wape", x))]
    return out


def verdict(lo: float, hi: float) -> str:
    return "model better" if hi < 0 else "baseline better" if lo > 0 else "not significant"


def compare(task: str, d, n: int, seed: int) -> pd.DataFrame:
    out = []
    for m in learned_models(task):
        for b, label in BASELINES[task].items():
            r = paired_bootstrap(f"model_{task}_{m}", find_run(f"baseline_{task}_{b}"), task, n=n,
                                 seed=seed, data=d)
            out.append(r.assign(model=m, loss=m.split("@")[1], ensemble=m.split("@")[0].endswith("_ens"),
                                baseline=label))
    t = pd.concat(out, ignore_index=True)
    col = "horizon" if task == "C" else "gap"
    t[col] = t["group"].map(GROUP[task])
    t["verdict"] = [verdict(lo, hi) for lo, hi in zip(t["ci_lo"], t["ci_hi"])]
    cols = ["model", "loss", "ensemble", "baseline", col]
    if task == "A":
        t["designated"] = [(b, g) in DESIGNATED_A for b, g in zip(t["baseline"], t["group"])]
        cols.append("designated")
    return t[cols + ["WAPE_a", "WAPE_b", "diff", "ci_lo", "ci_hi", "p_a_better", "verdict", "n_days",
                     "n_bins", "run_a", "run_b"]].rename(
        columns={"WAPE_a": "WAPE_model", "WAPE_b": "WAPE_baseline", "p_a_better": "p_model_better"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["C", "A"], choices=["A", "C"])
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    pd.set_option("display.width", 220)
    for task in args.tasks:
        t = compare(task, d, args.n, args.seed)
        out = TAB / f"significance_task{task}.csv"
        t.to_csv(out, index=False, float_format="%.5g")
        col = "horizon" if task == "C" else "gap"
        show = t.assign(cell=[f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for v, lo, hi in zip(t["diff"], t["ci_lo"], t["ci_hi"])])
        print(f"\nTask {task}: WAPE(model) - WAPE(baseline); 95 % day-block bootstrap CI ({args.n} resamples)")
        print(show.pivot_table(index="model", columns=["baseline", col], values="cell", aggfunc="first").to_string())
        print("\nSignificant (CI excludes 0):")
        s = t[t["verdict"] != "not significant"]
        print(s[["model", "baseline", col, "diff", "ci_lo", "ci_hi", "verdict"]].to_string(
            index=False, float_format=lambda v: f"{v:+.4f}"))
        print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
