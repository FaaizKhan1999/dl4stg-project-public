"""PEMS08 external validation (chunk 12): baselines, summary tables, significance and the figure.

    DL4STG_DATASET=pems08 python scripts/external_pems08.py --baselines   # HA + residual, ridge_ar_l1
    DL4STG_DATASET=pems08 python scripts/train_model.py --model <m> --task C --config configs/external/pems08/<m>.yaml
    DL4STG_DATASET=pems08 python scripts/external_pems08.py --summarise   # tables + figure
    DL4STG_DATASET=pems08 python scripts/external_pems08.py --baselines-a   # Task A: the hybrid
    DL4STG_DATASET=pems08 python scripts/train_model.py --model grin_{none,adj}_corr --task A --config configs/external/pems08/<m>.yaml
    DL4STG_DATASET=pems08 python scripts/external_pems08.py --summarise-a  # Task A tables

Everything is read from and written to results/external/pems08/ (src.dataset); the pilot's
results are only READ (results/tables/summary_spatial.csv, for the side-by-side table).

Baselines keep Lahore's selected hyperparameters (their latest Lahore runs' configs; no new
search): ha_decay (HA + residual, alpha 0.8) and ridge_ar_l1 (alpha 1e-3), fitted on days 1-35
(train), saved as runs baseline_C_<name> and as results/external/pems08/tables/baselines_taskC.csv
(the format of the pilot's table, read by src.models.compare).

--summarise writes results/external/pems08/tables/
  taskC_models.csv        test WAPE pooled and per horizon (learned: per-seed mean +- std), MAE
  taskC_significance.csv  paired day-block bootstrap (2000 resamples, 95 % CI) of every learned
                          model's seed ensemble against ridge_ar_l1, tcn_corr against tcn
  spatial_ablation.csv    primary: gwn_adjsp (shortest-road-distance kernel) and gwn_full (the same +
                          adaptive) vs gwn_none; sensitivity: gwn_adj (edge-list kernel) vs gwn_none
                          (seed ensembles); with the pilot's Graph WaveNet rows
and results/figures/final/external_forest_1col.* (both datasets on one axis).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
if os.environ.get("DL4STG_DATASET") != "pems08":
    sys.exit("run with DL4STG_DATASET=pems08")

import pandas as pd  # noqa: E402

from src import dataset as DS  # noqa: E402
from src import evaluate as E  # noqa: E402
from src.baselines import forecasting as FC  # noqa: E402
from src.models.select import Runner  # noqa: E402

PILOT_RUNS = REPO_ROOT / "results" / "runs"
PILOT_TAB = REPO_ROOT / "results" / "tables"
TAB = DS.TABLES_DIR
BASELINES = {"ha_decay": FC.HADecay, "ridge_ar_l1": FC.PooledLADAR}
LEARNED = ["tcn", "tcn_corr", "gwn_none", "gwn_none32", "gwn_adj", "gwn_full", "gwn_adjsp"]
ABLATION = [("gwn_adjsp", "gwn_none", "Graph WaveNet: distance graph vs no graph"),
            ("gwn_full", "gwn_none", "Graph WaveNet: distance graph + adaptive vs no graph"),
            ("gwn_full", "gwn_none32", "Graph WaveNet: distance graph + adaptive vs no graph, same capacity"),
            ("gwn_adj", "gwn_none", "Graph WaveNet: edge-list graph vs no graph (sensitivity)")]
# capacity check: gwn_none32 = no graph at gwn_full's setting (32 channels, dropout 0.1), so that
# gwn_full vs gwn_none32 changes only the graph (gwn_full vs gwn_none also doubles the channels)
# the distance graph (PRIMARY, chosen before any graph result) is the Gaussian kernel of the shortest
# road distance between every pair of sensors (DCRNN); the edge-list graph uses distance.csv's listed
# pairs only (40 edges, 15 isolated sensors)
PILOT_ROWS = {"Graph WaveNet: movements vs no graph": "Graph WaveNet: graph vs no graph",
              "Graph WaveNet: movements + adaptive vs no graph": "Graph WaveNet: graph + adaptive vs no graph"}


def pilot_hp(name: str) -> dict:
    """The latest pilot run's hyperparameters of baseline `name` (read-only)."""
    run = E.find_run(f"baseline_C_{name}", runs_dir=PILOT_RUNS)
    return json.loads((run / "config.json").read_text())["hyperparameters"], run.name


def baselines():
    d = DS.load()
    R = Runner(d, "C")
    inp, F, batch = R.ctx("test", 0)
    rows = []
    for name, cls in BASELINES.items():
        hp, src_run = pilot_hp(name)
        t0 = time.time()
        p = cls(**hp).fit(inp, F, "train", train_batch=R.train_batch("train")).predict(batch, F)
        res = E.score(p, d, "C", "test")
        E.save_run(f"baseline_C_{name}", p, res, {
            "task": "C", "baseline": name, "hyperparameters": hp, "dataset": DS.NAME,
            "selection": f"none: Lahore's selected hyperparameters (pilot run {src_run})", "fit_period": "train",
            "seconds_fit_and_predict_test": round(time.time() - t0, 1)})
        rows.append(E.tidy(name, res, "C"))
        print(name, hp, {k: round(float(v), 4) for k, v in res["headline"].items() if "WAPE" in k},
              f"{time.time() - t0:.0f}s", flush=True)
    TAB.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(TAB / "baselines_taskC.csv", index=False)
    E.rebuild_leaderboard()


def summarise():
    from src.viz.final_figs import external_forest_fig
    d = DS.load()
    E.rebuild_leaderboard()
    rows = []
    for name in list(BASELINES) + LEARNED:
        kind = "baseline" if name in BASELINES else "learned"
        run = f"baseline_C_{name}" if kind == "baseline" else f"model_C_{name}"
        try:
            path = E.find_run(run)
        except FileNotFoundError:
            print(f"missing: {run}")
            continue
        cfg = json.loads((path / "config.json").read_text())
        hd = json.loads((path / "metrics.json").read_text())["C_test"]   # learned: per-seed mean
        row = {"model": name, "kind": kind, "run": path.name, "epochs": cfg.get("epochs"),
               "seconds": json.dumps(cfg.get("seconds", cfg.get("seconds_fit_and_predict_test")))}
        for k in ("WAPE", "WAPE_seed_std", "WAPE_h1", "WAPE_h2", "WAPE_h4", "MAE"):
            row[k] = hd.get(k)
        if kind == "learned":
            row["WAPE_ensemble"] = json.loads((E.find_run(f"model_C_{name}_ens") / "metrics.json")
                                              .read_text())["C_test"]["WAPE"]
        rows.append(row)
    M = pd.DataFrame(rows)
    M.to_csv(TAB / "taskC_models.csv", index=False, float_format="%.5g")
    sig = []
    pairs = [(f"model_C_{m}_ens", "baseline_C_ridge_ar_l1") for m in LEARNED] + \
        [("baseline_C_ridge_ar_l1", "baseline_C_ha_decay"), ("model_C_tcn_corr_ens", "model_C_tcn_ens")]
    for a, b in pairs:
        try:
            t = E.paired_bootstrap(a, b, "C", data=d)
        except FileNotFoundError as e:
            print("skip", a, b, e)
            continue
        sig.append(t.assign(a=a, b=b))
    S_ = pd.concat(sig, ignore_index=True)
    S_.to_csv(TAB / "taskC_significance.csv", index=False, float_format="%.5g")
    abl = []
    for a, b, label in ABLATION:
        try:
            t = E.paired_bootstrap(f"model_C_{a}_ens", f"model_C_{b}_ens", "C", data=d)
        except FileNotFoundError:
            continue
        for _, r in t.iterrows():
            abl.append({"dataset": "PEMS08 (50 sensors)", "comparison": label, "group": r["group"],
                        "WAPE_with": r["WAPE_a"], "WAPE_without": r["WAPE_b"], "diff": r["diff"],
                        "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                        "significant": bool(r["ci_lo"] > 0 or r["ci_hi"] < 0), "n_days": r["n_days"]})
    sp = pd.read_csv(PILOT_TAB / "summary_spatial.csv")
    for src_label, label in PILOT_ROWS.items():
        r = sp[sp["comparison"] == src_label].iloc[0]
        abl.append({"dataset": "Lahore pilot (22 approaches)", "comparison": label + " (movements graph)",
                    "group": "pooled", "WAPE_with": r["WAPE_with"], "WAPE_without": r["WAPE_without"],
                    "diff": r["diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                    "significant": str(r["significant"]).lower() in ("yes", "true"), "n_days": 18})
    A = pd.DataFrame(abl)
    A.to_csv(TAB / "spatial_ablation.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    for X in (M, S_, A):
        print(X.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(external_forest_fig(A))


# ------------------------------------------------------------------ Task A (optional)
def baselines_a():
    """The hybrid (Lahore's rank / ridge) on the PEMS08 test masks (3 seeds; Lahore's outage-length
    distribution, src.splits.gap_masks)."""
    from src.baselines import gap_filling as GF
    d = DS.load()
    R = Runner(d, "A")
    run = E.find_run("baseline_A_hybrid_interp_lowrank", runs_dir=PILOT_RUNS)
    hp = json.loads((run / "config.json").read_text())["hyperparameters"]
    t0 = time.time()
    parts = []
    for seed in R.seeds:
        inp, F, rows = R.ctx("test", seed)
        parts.append(GF.HybridInterpLowRank(**hp).fit(inp, F, "train").predict(inp, F, rows, seed=seed))
    p = pd.concat(parts, ignore_index=True)
    res = E.score(p, d, "A", "test")
    E.save_run("baseline_A_hybrid_interp_lowrank", p, res, {
        "task": "A", "baseline": "hybrid_interp_lowrank", "hyperparameters": hp, "dataset": DS.NAME,
        "selection": f"none: Lahore's selected hyperparameters (pilot run {run.name})", "fit_period": "train",
        "seconds_fit_and_predict_test": round(time.time() - t0, 1)})
    pd.concat([E.tidy("hybrid_interp_lowrank", res, "A")]).to_csv(TAB / "baselines_taskA.csv", index=False)
    print({k: round(float(v), 4) for k, v in res["headline"].items() if "WAPE" in k})
    E.rebuild_leaderboard()


def sensitivity_a():
    """grin_adj_corr refitted for grin_none_corr's epoch count (sensitivity, not a selection): the
    graph makes an epoch ~2.6x slower, so within the 15-minute tuning limit grin_adj_corr reached 26
    epochs against grin_none_corr's 68. Saved as runs model_A_grin_adj_corr_eq and _eq_ens."""
    from src.models import experiments as X
    d = DS.load()
    ep = json.loads((E.find_run("model_A_grin_none_corr") / "config.json").read_text())["epochs"]
    cfg = json.loads((E.find_run("model_A_grin_adj_corr") / "config.json").read_text())
    t0 = time.time()
    pred = X.learned_fixed_epochs(d, "A", "grin_adj_corr@wape", fit_periods={}, test_split="test", epochs=ep)
    conf = {**{k: cfg[k] for k in ("task", "model", "class", "hyperparameters", "seeds", "train_seeds")},
            "epochs": ep, "dataset": DS.NAME, "fit_period": "train",
            "selection": f"none (sensitivity): grin_none_corr's selected epoch count ({ep}); grin_adj_corr's own "
                         f"selection stopped at the 15-minute limit ({cfg['epochs']} epochs)",
            "seconds": round(time.time() - t0, 1)}
    per = [E.score(g.drop(columns="train_seed"), d, "A", "test") for _, g in pred.groupby("train_seed")]
    E.save_run("model_A_grin_adj_corr_eq", pred, E.mean_over_seeds(per, sorted(pred["train_seed"].unique())), conf)
    ens = X.ensemble(pred, "A")
    E.save_run("model_A_grin_adj_corr_eq_ens", ens, E.score(ens, d, "A", "test"), {**conf, "ensemble": True})
    E.rebuild_leaderboard()
    print(ep, E.score(ens, d, "A", "test")["headline"])


def summarise_a():
    d = DS.load()
    E.rebuild_leaderboard()
    rows = []
    for name, run in [("hybrid", "baseline_A_hybrid_interp_lowrank"), ("grin_none_corr", "model_A_grin_none_corr"),
                      ("grin_adj_corr", "model_A_grin_adj_corr"),
                      ("grin_adj_corr, grin_none_corr's epochs (sensitivity)", "model_A_grin_adj_corr_eq")]:
        try:
            path = E.find_run(run)
        except FileNotFoundError:
            print("missing", run)
            continue
        cfg = json.loads((path / "config.json").read_text())
        hd = json.loads((path / "metrics.json").read_text())["A_test"]
        row = {"model": name, "run": path.name, "epochs": cfg.get("epochs"),
               "seconds": json.dumps(cfg.get("seconds", cfg.get("seconds_fit_and_predict_test")))}
        for k in ("WAPE_seed_mean", "WAPE_seed_std", "WAPE_short", "WAPE_long", "MAE_seed_mean"):
            row[k] = hd.get(k)
        rows.append(row)
    M = pd.DataFrame(rows)
    M.to_csv(TAB / "taskA_models.csv", index=False, float_format="%.5g")
    sig = []
    for a, b in [("model_A_grin_none_corr_ens", "baseline_A_hybrid_interp_lowrank"),
                 ("model_A_grin_adj_corr_ens", "baseline_A_hybrid_interp_lowrank"),
                 ("model_A_grin_adj_corr_ens", "model_A_grin_none_corr_ens"),
                 ("model_A_grin_adj_corr_eq_ens", "model_A_grin_none_corr_ens")]:
        try:
            sig.append(E.paired_bootstrap(a, b, "A", data=d).assign(a=a, b=b))
        except FileNotFoundError as e:
            print("skip", a, b, e)
    S_ = pd.concat(sig, ignore_index=True)
    S_.to_csv(TAB / "taskA_significance.csv", index=False, float_format="%.5g")
    sp = pd.read_csv(PILOT_TAB / "summary_spatial.csv")
    r = sp[sp["comparison"] == "GRIN: movements vs no graph"].iloc[0]
    abl = [{"dataset": "PEMS08 (50 sensors)", "comparison": "GRIN correction: distance graph vs no graph",
            "group": x["group"], "WAPE_with": x["WAPE_a"], "WAPE_without": x["WAPE_b"], "diff": x["diff"],
            "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"], "significant": bool(x["ci_lo"] > 0 or x["ci_hi"] < 0)}
           for _, x in S_[S_["a"].eq("model_A_grin_adj_corr_ens") & S_["b"].eq("model_A_grin_none_corr_ens")].iterrows()]
    abl += [{"dataset": "PEMS08 (50 sensors)", "comparison": "GRIN correction: distance graph (same epochs) vs no graph (sensitivity)",
             "group": x["group"], "WAPE_with": x["WAPE_a"], "WAPE_without": x["WAPE_b"], "diff": x["diff"],
             "ci_lo": x["ci_lo"], "ci_hi": x["ci_hi"], "significant": bool(x["ci_lo"] > 0 or x["ci_hi"] < 0)}
            for _, x in S_[S_["a"].eq("model_A_grin_adj_corr_eq_ens")].iterrows()]
    abl.append({"dataset": "Lahore pilot (22 approaches)", "comparison": "GRIN: movements graph vs no graph (not the correction variant)",
                "group": "pooled", "WAPE_with": r["WAPE_with"], "WAPE_without": r["WAPE_without"], "diff": r["diff"],
                "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "significant": True})
    A = pd.DataFrame(abl)
    A.to_csv(TAB / "spatial_ablation_taskA.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    for X in (M, S_, A):
        print(X.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--baselines-a", action="store_true")
    ap.add_argument("--summarise-a", action="store_true")
    ap.add_argument("--sensitivity-a", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    if args.baselines:
        baselines()
    if args.summarise:
        summarise()
    if args.baselines_a:
        baselines_a()
    if args.sensitivity_a:
        sensitivity_a()
    if args.summarise_a:
        summarise_a()


if __name__ == "__main__":
    main()
