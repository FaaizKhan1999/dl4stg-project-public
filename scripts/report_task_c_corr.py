"""Task C: correction models (tcn_corr, mlp_corr) and the stack, against ridge_ar_l1 and tcn@wape.

    python scripts/report_task_c_corr.py [--n 2000]

Writes
    results/tables/corr_stack_taskC.csv         test WAPE pooled and per horizon, cross-fitted (@wape)
                                                and in-sample (@insample) correction runs (learned: per-seed
                                                mean +- std over the training seeds; *_ens: their
                                                averaged prediction; combo_C_stack: one prediction)
    results/tables/significance_taskC_corr.csv  WAPE(model) - WAPE(reference), paired day-block
                                                bootstrap (src.evaluate.paired_bootstrap), pooled
                                                and per horizon; references ridge_ar_l1, tcn@wape
                                                and its ensemble tcn_ens@wape
Run scripts/stack_task_c.py first.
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
# @wape: the current (cross-fitted, chunk 8c) correction runs; @insample: the chunk 8b runs whose
# training cases had in-sample ridge forecasts; stack@members5: the first stack (5 members)
ROWS = ["ridge_ar_l1", "ha_decay", "tcn@wape", "tcn_ens@wape", "gwn_none@wape", "mlp@wape",
        "tcn_corr@insample", "tcn_corr_ens@insample", "mlp_corr@insample", "mlp_corr_ens@insample",
        "tcn_corr@wape", "tcn_corr_ens@wape", "mlp_corr@wape", "mlp_corr_ens@wape", "stack@members5", "stack"]
MODELS = ["tcn_corr@insample", "tcn_corr_ens@insample", "mlp_corr@insample", "mlp_corr_ens@insample",
          "tcn_corr@wape", "tcn_corr_ens@wape", "mlp_corr@wape", "mlp_corr_ens@wape", "stack@members5", "stack"]
REFS = ["ridge_ar_l1", "tcn@wape", "tcn_ens@wape"]
HZ = {"pooled": "pooled", "horizon=1": "15 min", "horizon=2": "30 min", "horizon=4": "60 min"}
COLS = {"WAPE": "pooled", "WAPE_h1": "15 min", "WAPE_h2": "30 min", "WAPE_h4": "60 min"}


def run_name(n: str) -> str:
    if n.startswith("stack"):
        return "combo_C_" + n
    return f"baseline_C_{n}" if "@" not in n else f"model_C_{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    pd.set_option("display.width", 220)
    d = load_pilot()
    rows = []
    for n in ROWS:
        try:
            r = find_run(run_name(n))
        except FileNotFoundError:
            print(f"(no run for {n})")
            continue
        h = json.loads((r / "metrics.json").read_text())["C_test"]
        rows.append({"name": n, "run": r.name, "n_seeds": h.get("n_seeds", 1),
                     **{k: h.get(k, np.nan) for k in COLS}, **{f"{k}_std": h.get(f"{k}_seed_std", np.nan) for k in COLS},
                     "MAE": h.get("MAE"), "RMSE": h.get("RMSE")})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "corr_stack_taskC.csv", index=False, float_format="%.5g")
    cell = lambda v, s: f"{v:.4f}" + (f" ± {s:.4f}" if np.isfinite(s) else "")  # noqa: E731
    print("Task C test WAPE (learned: per-seed mean ± std over 3 training seeds)")
    print(pd.DataFrame({lab: [cell(v, s) for v, s in zip(t[k], t[f"{k}_std"])] for k, lab in COLS.items()},
                       index=t["name"]).to_string())

    have = set(t["name"])
    sig = []
    for m in MODELS:
        for b in REFS:
            if m in have and b in have:
                r = paired_bootstrap(run_name(m), run_name(b), "C", n=args.n, data=d)
                sig.append(r.assign(model=m, reference=b))
    if not sig:
        return
    s = pd.concat(sig, ignore_index=True)
    s["horizon"] = s["group"].map(HZ)
    s["verdict"] = np.where(s["ci_hi"] < 0, "model better", np.where(s["ci_lo"] > 0, "reference better",
                                                                     "not significant"))
    s = s[["model", "reference", "horizon", "WAPE_a", "WAPE_b", "diff", "ci_lo", "ci_hi", "p_a_better",
           "verdict", "n_days", "n_bins", "run_a", "run_b"]].rename(
        columns={"WAPE_a": "WAPE_model", "WAPE_b": "WAPE_reference", "p_a_better": "p_model_better"})
    s.to_csv(TAB / "significance_taskC_corr.csv", index=False, float_format="%.5g")
    print(f"\nWAPE(model) - WAPE(reference), 95 % day-block bootstrap CI ({args.n} resamples)")
    show = s.assign(cell=[f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]" for v, lo, hi in zip(s["diff"], s["ci_lo"], s["ci_hi"])])
    for b in REFS:
        x = show[show["reference"] == b]
        if len(x):
            print(f"\n  vs {b}")
            print(x.pivot(index="model", columns="horizon", values="cell")[list(HZ.values())].to_string())


if __name__ == "__main__":
    main()
