"""Task A results: learned models next to the baselines (test period, frozen masks).

    python scripts/report_task_a.py [--models unet_1x1@wape ... grin_movements@wape mlp@wape]
                                    [--baselines hybrid_interp_lowrank day_scaled_ha ...]

Re-scores the saved test predictions of each run (no refitting). Every number is the MEAN OVER
THE 3 FROZEN MASK SEEDS of the per-training-seed mean; *_seed_std is the std over training seeds
(learned models with several training seeds, column train_seed; empty otherwise). Short / long:
hidden blocks < 75 min / >= 75 min. Model names <model>@<loss> = the latest run of that model
trained with that loss. Writes
    results/tables/models_taskA.csv             WAPE, MAE, RMSE, MAPE for all, short and long gaps
    results/tables/models_taskA_breakdowns.csv  by gap length (15-60, 60-120, 120-240, 240+ min),
                                                share of the approach's neighbours observed at the
                                                hidden bin (none / some / all), hour, site
    results/tables/spatial_gain_taskA.csv       spatial ablations: U-Net v1 3x3 vs 1x1, U-Net v2
                                                (correction) 3x3 vs 1x1, 3-D U-Net k = 3 vs 1 (grid);
                                                GRIN movements vs none (graph); paired day-block
                                                bootstrap CI
"""
import argparse
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, paired_bootstrap, score  # noqa: E402

RUNS = REPO_ROOT / "results" / "runs"
TAB = REPO_ROOT / "results" / "tables"
MODELS = ["unet_1x1@wape", "unet_3x3@wape", "unet2_corr_1x1@wape", "unet2_corr_3x3@wape", "unet3d_1@wape",
          "unet3d_3@wape", "grin_none@wape", "grin_movements@wape", "grin_corr@wape", "grin_none_corr@wape", "grin_none_corr_ens@wape", "route", "mlp@huber", "mlp@wape"]
BASELINES = ["hybrid_interp_lowrank", "day_scaled_ha", "linear_interp", "low_rank", "hist_avg"]
GAPS = {"all": None, "short": "short (<75 min)", "long": "long (>=75 min)"}
# gap-length buckets from the scored block_len levels (src.evaluate.BLOCK_LABELS)
GAP_LEN = {"15-30": "15-60", "45-60": "15-60", "75-120": "60-120", "135-240": "120-240",
           "255-480": "240+", "495-780": "240+"}
GAP_ORDER = ["15-60", "60-120", "120-240", "240+"]
BY = {"gap_length": "block_len", "neighbours_observed": "neighbours_observed", "hour": "hour", "site": "site"}
SPATIAL = [("grid (U-Net v1 3x3 vs 1x1)", "unet_3x3@wape", "unet_1x1@wape"),
           ("grid (U-Net v2 correction 3x3 vs 1x1)", "unet2_corr_3x3@wape", "unet2_corr_1x1@wape"),
           ("grid (3-D U-Net k=3 vs k=1)", "unet3d_3@wape", "unet3d_1@wape"),
           ("graph (GRIN movements vs none)", "grin_movements@wape", "grin_none@wape")]
METRICS = ("WAPE", "MAE", "RMSE", "MAPE")


def latest(name: str) -> Path:
    for kind in ("model", "baseline"):
        try:
            return find_run(f"{kind}_A_{name}", RUNS)
        except FileNotFoundError:
            pass
    raise FileNotFoundError(name)


def scores(d, run: Path) -> list[dict]:
    """One score() per training seed (one for baselines and single-model runs)."""
    p = pd.read_parquet(run / "predictions.parquet")
    if "train_seed" in p and p["train_seed"].notna().any():
        return [score(g.drop(columns="train_seed"), d, "A", "test") for _, g in p.groupby("train_seed")]
    return [score(p, d, "A", "test")]


def gap_metrics(res: dict) -> dict:
    """{gap: {metric: mean over mask seeds}} for all / short / long."""
    s, b = res["summary"], res["breakdowns"]
    s = s[(s["variant"] == "main") & s["group"].str.startswith("seed=")]
    b = b[(b["variant"] == "main") & b["group"].str.startswith("seed=") & (b["by"] == "block")]
    out = {"all": {m: s[m].mean() for m in METRICS} | {"n": s["n"].mean()}}
    for gap, lvl in GAPS.items():
        if lvl:
            g = b[b["level"] == lvl]
            out[gap] = {m: g[m].mean() for m in METRICS} | {"n": g["n"].mean()}
    return out


def breakdown(res: dict, by: str) -> pd.DataFrame:
    """level -> WAPE, MAE (mean over mask seeds) and n (mean scored bins per mask seed)."""
    b = res["breakdowns"]
    b = b[(b["variant"] == "main") & b["group"].str.startswith("seed=") & (b["by"] == BY[by])].copy()
    if by == "gap_length":   # pool the finer buckets: sums of |e| and of y per mask seed
        b["ae"] = b["MAE"] * b["n"]
        b["y"] = b["ae"] / b["WAPE"]
        b["level"] = b["level"].map(GAP_LEN)
        g = b.groupby(["group", "level"])[["ae", "y", "n"]].sum()
        g["WAPE"], g["MAE"] = g["ae"] / g["y"], g["ae"] / g["n"]
        b = g.reset_index()
    return b.groupby("level")[["WAPE", "MAE", "n"]].mean()


def pm(v, sd, nd=4):
    return f"{v:.{nd}f}" if pd.isna(sd) else f"{v:.{nd}f} ± {sd:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--baselines", nargs="+", default=BASELINES)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    rows, brk, have = [], [], []
    for kind, names in (("model", args.models), ("baseline", args.baselines)):
        for n in names:
            try:
                run = latest(n)
            except FileNotFoundError:
                print(f"(no run for {n})")
                continue
            have.append(n)
            per = scores(d, run)
            gm = [gap_metrics(r) for r in per]
            for gap in GAPS:
                r = {"name": n, "kind": kind, "loss": n.split("@")[1] if "@" in n else None, "run": run.name,
                     "n_train_seeds": len(per), "gap": gap, "n_per_mask_seed": round(gm[0][gap]["n"], 1)}
                for m in METRICS:
                    v = [x[gap][m] for x in gm]
                    r[m] = float(np.mean(v))
                    r[f"{m}_seed_std"] = float(np.std(v)) if len(per) > 1 else np.nan
                rows.append(r)
            for by in BY:
                bs = [breakdown(r, by) for r in per]
                x = pd.concat(bs, keys=range(len(bs)), names=["ts"]).groupby("level")
                f = x[["WAPE", "MAE", "n"]].mean()
                f["WAPE_seed_std"] = x["WAPE"].std(ddof=0) if len(per) > 1 else np.nan
                brk.append(f.reset_index().assign(name=n, kind=kind, by=by))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "models_taskA.csv", index=False, float_format="%.4g")
    b = pd.concat(brk, ignore_index=True)[["name", "kind", "by", "level", "n", "WAPE", "WAPE_seed_std", "MAE"]]
    b.to_csv(TAB / "models_taskA_breakdowns.csv", index=False, float_format="%.4g")

    pd.set_option("display.width", 220)
    print("\nTask A test WAPE (main scored bins): mean over the 3 frozen mask seeds of the per-training-seed "
          "mean ± std over training seeds")
    tab = t.assign(cell=[pm(v, s) for v, s in zip(t["WAPE"], t["WAPE_seed_std"])])
    print(tab.pivot(index="name", columns="gap", values="cell")[list(GAPS)].reindex(have).to_string())
    for m in ("MAE", "RMSE", "MAPE"):
        print(f"\n{m}")
        print(t.pivot(index="name", columns="gap", values=m)[list(GAPS)].reindex(have).round(2).to_string())
    for by in BY:
        x = b[b["by"] == by].copy()
        if by == "hour":
            x["level"] = x["level"].astype(float).astype(int)
        w = x.pivot(index="name", columns="level", values="WAPE").reindex(have)
        if by == "gap_length":
            w = w.reindex(columns=GAP_ORDER)
        print(f"\nWAPE by {by}")
        print(w.round(4 if by in ("gap_length", "neighbours_observed") else 3).to_string())
        if by in ("gap_length", "neighbours_observed"):
            print("n per mask seed:", x.groupby("level")["n"].first().reindex(w.columns).round(1).to_dict())
    sp = []
    for rep, a, b0 in SPATIAL:
        if a in have and b0 in have:
            sp.append(paired_bootstrap(latest(a), latest(b0), "A", data=d).assign(representation=rep, model=a,
                                                                                   without=b0))
    if sp:
        sp = pd.concat(sp, ignore_index=True)
        sp["gap"] = sp["group"].map({"pooled": "all", "short": "short", "long": "long"})
        sp = sp[["representation", "model", "without", "gap", "WAPE_a", "WAPE_b", "diff", "ci_lo", "ci_hi",
                 "p_a_better", "n_days", "n_bins"]].rename(
            columns={"WAPE_a": "WAPE_with", "WAPE_b": "WAPE_without", "diff": "gain", "p_a_better": "p_with_better"})
        sp.to_csv(TAB / "spatial_gain_taskA.csv", index=False, float_format="%.5g")
        print("\nSpatial gain, WAPE(with) - WAPE(without) (negative = information between cells / approaches "
              "helps); 95 % paired day-block bootstrap CI")
        print(sp[["representation", "gap", "WAPE_with", "WAPE_without", "gain", "ci_lo", "ci_hi"]].to_string(
            index=False, float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
