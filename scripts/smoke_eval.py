"""Smoke test of the evaluation pipeline with two throwaway models, all three tasks.

    python scripts/smoke_eval.py [--split test]

- oracle: the truth (must score 0)
- hist_avg: mean count by approach x day of week x bin, fitted on the training period only,
  from model_inputs(). Task B has no history for the held-out site, so it predicts the mean
  profile of the visible target approaches. Task C ignores the input window.
Not baselines (those are step 4); this only exercises splits -> inputs -> score -> save_run.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import rebuild_leaderboard, save_run, score  # noqa: E402


def profile(inputs_counts: pd.DataFrame) -> pd.DataFrame:
    c = inputs_counts[S.in_period(inputs_counts["bin"], "train") & inputs_counts["observed"]]
    return c.groupby(["approach_id", "dow", "slot"])["count"].mean().rename("y_hat").reset_index()


def predict_profile(rows: pd.DataFrame, prof: pd.DataFrame) -> pd.Series:
    """rows: approach_id, bin. Fallbacks: approach x slot, then approach mean."""
    r = rows.assign(dow=rows["bin"].dt.day_of_week,
                    slot=((rows["bin"].dt.hour - 6) * 4 + rows["bin"].dt.minute // 15))
    y = r.merge(prof, on=["approach_id", "dow", "slot"], how="left")["y_hat"]
    p2 = prof.groupby(["approach_id", "slot"])["y_hat"].mean().rename("y2").reset_index()
    y = y.fillna(r.merge(p2, on=["approach_id", "slot"], how="left")["y2"])
    p3 = prof.groupby("approach_id")["y_hat"].mean().rename("y3").reset_index()
    y = y.fillna(r.merge(p3, on="approach_id", how="left")["y3"])
    return y.to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    split = ap.parse_args().split
    d = load_pilot()
    truth = d["counts_15min"].set_index(["approach_id", "bin"])["count"]
    preds = {"oracle": [], "hist_avg": []}

    def add(task, rows, yhat_ha, fold=None, seed=None, horizon=None):
        base = pd.DataFrame({"task": task, "fold": fold, "seed": seed, "horizon": horizon,
                             "approach_id": rows["approach_id"].to_numpy(),
                             "bin": rows["bin"].to_numpy()})
        o = base.copy()
        o["y_hat"] = truth.reindex(pd.MultiIndex.from_frame(rows[["approach_id", "bin"]])).to_numpy()
        preds["oracle"].append(o)
        h = base.copy()
        h["y_hat"] = yhat_ha
        preds["hist_avg"].append(h)

    # Task A
    for seed in S.SEEDS:
        m = S.load_gap_masks(split, seed)
        prof = profile(S.model_inputs(d, "A", mask=m)["counts"])
        add("A", m, predict_profile(m, prof), seed=seed)

    # Task B: every observed bin of held-out targets + the new camera in the split
    c = d["counts_15min"]
    cs = c[S.in_period(c["bin"], split) & c["observed"]]
    for f in S.load_folds():
        inp = S.model_inputs(d, "B", fold=f)["counts"]
        prof = profile(inp)
        vis = prof[prof["approach_id"].isin(set(S.load_targets()) - set(f.held_out))]
        mean_prof = vis.groupby(["dow", "slot"])["y_hat"].mean().reset_index()
        rows = cs[cs["approach_id"].isin(list(f.scored) + [S.NEW_CAMERA])][["approach_id", "bin"]]
        r = rows.assign(dow=rows["bin"].dt.day_of_week,
                        slot=((rows["bin"].dt.hour - 6) * 4 + rows["bin"].dt.minute // 15))
        y = r.merge(mean_prof, on=["dow", "slot"], how="left")["y_hat"].to_numpy()
        add("B", rows, y, fold=f.fold)

    # Task C
    o = S.load_forecast_origins(split)
    prof = profile(S.model_inputs(d, "C")["counts"])
    for h, g in o.groupby("horizon"):
        rows = g.rename(columns={"target_bin": "bin"})[["approach_id", "bin"]]
        add("C", rows, predict_profile(rows, prof), horizon=int(h))

    out = {}
    for name, parts in preds.items():
        pred = pd.concat(parts, ignore_index=True)
        res = []
        for task in ("A", "B", "C"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                r = score(pred, d, task, split)
            for x in w:
                print(f"  [{name} {task}] warning: {x.message}")
            res.append(r)
            out[(name, task)] = r["headline"]
        path = save_run(f"smoke_{name}_{split}", pred, res,
                        {"model": name, "split": split, "purpose": "smoke test of evaluation"})
        print(f"saved {path.relative_to(REPO_ROOT)}")
    for (name, task), h in out.items():
        print(f"{name:9s} task {task}: " + json.dumps(h))
    lb = rebuild_leaderboard()
    print(f"leaderboard rebuilt: {len(lb)} rows")


if __name__ == "__main__":
    main()
