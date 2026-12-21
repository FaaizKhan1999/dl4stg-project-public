"""Task C stacking: a non-negative linear combination of forecasters, per horizon.

    python scripts/stack_task_c.py [--members ridge_ar_l1 ha_decay tcn@wape ...]

Members (default): ridge_ar_l1, HA + residual (ha_decay), tcn@wape, gwn_none@wape, mlp@wape and
the cross-fitted correction models tcn_corr@wape, mlp_corr@wape (chunk 8c; the first stack, run
combo_C_stack@members5, had only the first five), each with its selected setting (read from its
latest run's config).
1. Validation predictions, as in tuning: every member fitted on train_tune predicts val1 and val2.
   Baselines are refitted with their selected hyperparameters; learned models are retrained on
   train_tune with their selected setting for their selected epoch count, one model per training
   seed (0, 1, 2), and their seed-averaged prediction is used. Check: the retrained models' pooled
   validation error is printed next to the one their run recorded during tuning.
2. Weights per horizon h: w >= 0, sum w = 1, minimising WAPE (sum |y - sum_k w_k p_k|) over the
   main-scored bins of val1 + val2 together (a linear programme, scipy HiGHS). Nothing from the
   test period is used.
3. Test: the same weights applied to the members' test predictions (their latest runs: baselines
   fitted on train; learned models refitted on train, seed-averaged = the *_ens prediction).
   Saved as run combo_C_stack; weights -> results/tables/stack_weights_taskC.csv.
4. Validation estimate of the stack (results/tables/stack_val_taskC.csv): its weights are fitted on
   val1 + val2, so the in-sample error there is optimistic; the cross-window error fits the
   weights on one window and scores the other (both ways). The same for the five-member stack
   (without the correction models), and each member's own (seed-averaged) validation error.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from src import evaluate as E  # noqa: E402
from src import splits as S  # noqa: E402
from src.baselines import forecasting as FC  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, rebuild_leaderboard, save_run, score  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.select import Runner  # noqa: E402
from src.models.train import train  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
BASELINES = {"ridge_ar_l1": FC.PooledLADAR, "ha_decay": FC.HADecay}
LEARNED = ["tcn@wape", "gwn_none@wape", "mlp@wape", "tcn_corr@wape", "mlp_corr@wape"]
MEMBERS = ["ridge_ar_l1", "ha_decay"] + LEARNED
KEY = ["horizon", "approach_id", "bin"]


def run_of(m: str) -> Path:
    return find_run(f"baseline_C_{m}" if m in BASELINES else f"model_C_{m}")


def seed_mean(p: pd.DataFrame) -> pd.DataFrame:
    """One prediction per row: the mean over the training seeds (column `seed`), if any."""
    if "seed" in p and p["seed"].notna().any():
        cols = [c for c in p.columns if c not in ("y_hat", "seed")]
        p = p.groupby(KEY, sort=False, as_index=False).agg(
            {**{c: "first" for c in cols if c not in KEY}, "y_hat": "mean"})
        p["seed"] = np.nan
    return p


def val_predictions(d, R: Runner, m: str, log) -> dict:
    """{window: prediction frame} of member m fitted on train_tune."""
    cfg = json.loads((run_of(m) / "config.json").read_text())
    hp = cfg["hyperparameters"]
    out = {}
    t0 = time.time()
    if m in BASELINES:
        inp, F, _ = R.ctx("val", 0)
        model = BASELINES[m](**hp).fit(inp, F, "train_tune", train_batch=R.train_batch("train_tune"))
        for w in S.VAL_WINDOWS:
            _, F, batch = R.ctx(w, 0)
            out[w] = model.predict(batch, F)
        log(f"{m}: {hp}, {time.time() - t0:.0f}s")
        return out
    name = m.split("@")[0]
    cls = registry.get(cfg["model"], "C")
    models = R.replicas(cls, hp, "train_tune")
    train(models, epochs=cfg["epochs"], log=None)
    err, _ = R.val_error(models)
    for w in S.VAL_WINDOWS:
        out[w] = R.predict(models, w)          # Task C: the mean over the training seeds
    log(f"{m} ({name}): {cfg['epochs']} epochs x {len(models)} seeds, {time.time() - t0:.0f}s; pooled "
        f"validation error {err:.1f} (recorded in tuning: {cfg['val_pooled_abs_error']:.1f}, "
        f"ratio {err / cfg['val_pooled_abs_error']:.6f})")
    return out


def matrix(d, preds: dict, split: str) -> pd.DataFrame:
    """Main-scored rows of `split` with the truth y and one column per member."""
    req = E._required(d, "C", split)
    req = req[req["in_main"]][KEY + ["y"]].copy()
    for m, p in preds.items():
        p = E._norm_pred(seed_mean(p), "C")[KEY + ["y_hat"]].rename(columns={"y_hat": m})
        req = req.merge(p, on=KEY, how="left")
    if req[list(preds)].isna().any().any():
        raise E.MissingPredictions(f"{split}: members lack predictions")
    return req


def fit_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin_w sum |y - P w|, w >= 0, sum w = 1 (LP: variables w [K], t [n] >= |y - P w|)."""
    n, K = P.shape
    c = np.r_[np.zeros(K), np.ones(n)]
    from scipy.sparse import bmat, csr_matrix, identity
    I = identity(n, format="csr")
    Ps = csr_matrix(P)
    A_ub = bmat([[-Ps, -I], [Ps, -I]], format="csr")          # y - Pw <= t, Pw - y <= t
    b_ub = np.r_[-y, y]
    A_eq = np.r_[np.ones(K), np.zeros(n)][None, :]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                bounds=[(0, None)] * K + [(0, None)] * n, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    w = np.clip(r.x[:K], 0, None)
    return w / w.sum()


def stack_validation(V: pd.DataFrame, sets: dict) -> pd.DataFrame:
    """Per member set: the stack's pooled validation error in-sample (weights per horizon fitted
    on val1 + val2 and scored there) and cross-window (weights fitted on val1 scored on val2, and
    the other way round; an honest validation estimate, comparable with the members' errors), plus
    each member's own error, all summed over horizons and both windows."""
    rows = []
    for name, ms in sets.items():
        ins = cross = 0.0
        for h in sorted(V["horizon"].unique()):
            v = V[V["horizon"] == h]
            w = fit_weights(v[ms].to_numpy(float), v["y"].to_numpy(float))
            ins += float(np.abs(v[ms].to_numpy(float) @ w - v["y"]).sum())
            for fit_w, score_w in [("val", "val2"), ("val2", "val")]:
                a, b = v[v["window"] == fit_w], v[v["window"] == score_w]
                wf = fit_weights(a[ms].to_numpy(float), a["y"].to_numpy(float))
                cross += float(np.abs(b[ms].to_numpy(float) @ wf - b["y"]).sum())
        rows.append({"stack": name, "members": " ".join(ms), "val_insample": ins, "val_cross_window": cross,
                     "val_WAPE_cross_window": cross / float(V["y"].sum())})
    for m in sets[max(sets, key=lambda k: len(sets[k]))]:
        e = float(np.abs(V[m] - V["y"]).sum())
        rows.append({"stack": f"member {m}", "members": m, "val_insample": e, "val_cross_window": e,
                     "val_WAPE_cross_window": e / float(V["y"].sum())})
    return pd.DataFrame(rows)


def main():
    global MEMBERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", default=MEMBERS)
    MEMBERS = ap.parse_args().members
    warnings.simplefilter("ignore")
    t0 = time.time()
    d = load_pilot()
    R = Runner(d, "C", seeds=[0, 1, 2])
    val = {w: {} for w in S.VAL_WINDOWS}
    for m in MEMBERS:
        for w, p in val_predictions(d, R, m, print).items():
            val[w][m] = p
    V = pd.concat([matrix(d, val[w], w).assign(window=w) for w in S.VAL_WINDOWS], ignore_index=True)
    test = {m: pd.read_parquet(run_of(m) / "predictions.parquet") for m in MEMBERS}
    T = matrix(d, test, "test")

    rows, parts = [], []
    for h in sorted(V["horizon"].unique()):
        v = V[V["horizon"] == h]
        w = fit_weights(v[MEMBERS].to_numpy(float), v["y"].to_numpy(float))
        stack_v = v[MEMBERS].to_numpy(float) @ w
        r = {"horizon": int(h), **{f"w_{m}": round(float(x), 4) for m, x in zip(MEMBERS, w)},
             "val_WAPE_stack": float(np.abs(stack_v - v["y"]).sum() / v["y"].sum()),
             **{f"val_WAPE_{m}": float(np.abs(v[m] - v["y"]).sum() / v["y"].sum()) for m in MEMBERS},
             "n_val_bins": len(v)}
        rows.append(r)
        # test: every predicted row (main or not) of this horizon gets the same combination
        base = seed_mean(test[MEMBERS[0]])
        base = base[base["horizon"] == h].copy()
        for m in MEMBERS:
            p = seed_mean(test[m])[KEY + ["y_hat"]].rename(columns={"y_hat": m})
            base = base.merge(p, on=KEY, how="left")
        base["y_hat"] = np.maximum(base[MEMBERS].to_numpy(float) @ w, 0)
        parts.append(base.drop(columns=MEMBERS))
    W = pd.DataFrame(rows)
    W.to_csv(TAB / "stack_weights_taskC.csv", index=False, float_format="%.5g")
    sv = stack_validation(V, {"members7": MEMBERS, "members5": [m for m in MEMBERS if "corr" not in m]})
    sv.to_csv(TAB / "stack_val_taskC.csv", index=False, float_format="%.6g")
    print("\nStack validation error (pooled over val1 + val2, all horizons): in-sample (weights fitted on both "
          "windows) and cross-window (weights fitted on one window, scored on the other)")
    print(sv.to_string(index=False))
    pd.set_option("display.width", 200)
    print("\nStack weights per horizon (fitted on val1 + val2 main-scored bins; WAPE there is in-sample for the stack)")
    print(W.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    pred = pd.concat(parts, ignore_index=True)
    res = score(pred, d, "C", "test")
    cfg = {"task": "C", "model": "stack of " + ", ".join(MEMBERS),
           "members": {m: run_of(m).name for m in MEMBERS},
           "weights": {int(r["horizon"]): {m: r[f"w_{m}"] for m in MEMBERS} for r in rows},
           "fit": "per horizon, w >= 0, sum w = 1, min WAPE on the main-scored bins of val1 + val2 "
                  "(members fitted on train_tune; learned members: seed-averaged)",
           "prediction": "the same weights on the members' test predictions (learned: seed-averaged)",
           "seconds": round(time.time() - t0, 1)}
    out = save_run("combo_C_stack", pred, res, cfg)
    h = res["headline"]
    print(f"\n{out.name}: test WAPE {h['WAPE']} ({time.time() - t0:.0f}s)")
    rebuild_leaderboard()


if __name__ == "__main__":
    main()
