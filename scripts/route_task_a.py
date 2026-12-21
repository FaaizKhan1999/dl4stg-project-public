"""Task A routing model route_A: linear interpolation in short visible gaps, grin_none_corr's
seed ensemble in long ones.

    python scripts/route_task_a.py [--n 2000]

Every hidden bin is routed by the length of its visible gap: the run of unobserved bins (hidden +
naturally missing) of the same approach and day that contains it, as the model sees it in its
inputs (src.baselines.gap_filling.visible_gap_minutes, the hybrid's definition). Gap < tau ->
linear interpolation, gap >= tau -> grin_none_corr's ensemble (the mean of its 3 training seeds'
predictions). Both are known at prediction time; nothing else is learned.

tau from TAUS (minutes) by the pooled-validation rule: total absolute error over the main-scored
hidden bins of val1 + val2, all 3 mask seeds, with both parts fitted on train_tune (linear
interpolation: no fit; grin_none_corr: retrained on train_tune with its selected setting and epoch
count, 3 training seeds, checked against the validation error its run recorded); ties within
0.1 % go to the earlier tau in TAUS (shorter, i.e. closer to always using grin_none_corr).
Test: the latest linear_interp baseline run and model_A_grin_none_corr_ens@wape, routed with the
chosen tau. Saved as run model_A_route.
Writes results/tables/route_taskA.csv (validation error per tau) and
results/tables/significance_route_taskA.csv (paired day-block bootstrap against the hybrid,
grin_none_corr and its ensemble; all / short / long gaps).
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

from src import splits as S  # noqa: E402
from src.baselines.gap_filling import LinearInterpolation, visible_gap_minutes  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, paired_bootstrap, rebuild_leaderboard, save_run, score  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.select import TIE_TOL, Runner  # noqa: E402
from src.models.train import train  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
TAUS = [30, 45, 60, 75, 90, 120, 150, 180, 240]
GRIN = "grin_none_corr@wape"
KEY = ["seed", "approach_id", "bin"]


def route(interp: pd.DataFrame, grin: pd.DataFrame, gap: np.ndarray, tau: int) -> pd.DataFrame:
    """interp's rows with y_hat from interp where gap < tau, else from grin (matched on KEY)."""
    g = interp[KEY].merge(grin[KEY + ["y_hat"]], on=KEY, how="left")["y_hat"].to_numpy()
    if np.isnan(g).any():
        raise ValueError(f"{int(np.isnan(g).sum())} rows without a grin_none_corr prediction")
    out = interp.copy()
    out["y_hat"] = np.where(gap < tau, interp["y_hat"].to_numpy(), g)
    return out


def interp_and_gap(R: Runner, split: str, fit: str):
    """Linear interpolation's predictions of every mask seed and each row's visible gap (min)."""
    parts, gaps = [], []
    for seed in R.seeds:
        inp, F, rows = R.ctx(split, seed)
        parts.append(LinearInterpolation().fit(inp, F, fit).predict(inp, F, rows, seed=seed))
        gaps.append(visible_gap_minutes(inp, rows))
    return pd.concat(parts, ignore_index=True), np.concatenate(gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    t0 = time.time()
    d = load_pilot()
    cfg = json.loads((find_run(f"model_A_{GRIN}") / "config.json").read_text())
    R = Runner(d, "A", train_seeds=cfg.get("train_seeds") or [0, 1, 2])

    # ---------------------------------------------------------------- validation
    models = R.replicas(registry.get(cfg["model"], "A"), cfg["hyperparameters"], "train_tune")
    train(models, epochs=cfg["epochs"], log=None)
    err, _ = R.val_error(models)
    print(f"{GRIN} retrained on train_tune ({cfg['epochs']} epochs x {len(models)} seeds, {time.time() - t0:.0f}s): "
          f"pooled validation error {err:.1f} (recorded in tuning {cfg['val_pooled_abs_error']:.1f}, "
          f"ratio {err / cfg['val_pooled_abs_error']:.6f})")
    val = {w: (*interp_and_gap(R, w, "train_tune"), R.mean_prediction(models, w)) for w in S.VAL_WINDOWS}
    rows = []
    for tau in TAUS:
        e = y = 0.0
        for w, (ip, gap, gp) in val.items():
            a, b = R.pooled(route(ip, gp, gap, tau), w)
            e, y = e + a, y + b
        rows.append({"tau_min": tau, "val_pooled_abs_error": e, "val_WAPE": e / y})
    for name, w_gap in (("linear interpolation only", np.inf), (f"{GRIN} ensemble only", -np.inf)):
        e = y = 0.0
        for w, (ip, gap, gp) in val.items():
            a, b = R.pooled(route(ip, gp, np.full(len(gap), 0.0), w_gap), w)
            e, y = e + a, y + b
        rows.append({"tau_min": name, "val_pooled_abs_error": e, "val_WAPE": e / y})
    V = pd.DataFrame(rows)
    grid = V[V["tau_min"].isin(TAUS)]
    best = grid["val_pooled_abs_error"].min()
    tau = int(next(t for t, e in zip(grid["tau_min"], grid["val_pooled_abs_error"]) if e <= best * (1 + TIE_TOL)))
    V["chosen"] = V["tau_min"].astype(str) == str(tau)
    V.to_csv(TAB / "route_taskA.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print("\nPooled validation error per tau (val1 + val2, 3 mask seeds; both parts fitted on train_tune)")
    print(V.to_string(index=False))
    print(f"chosen tau = {tau} min")

    # ---------------------------------------------------------------- test
    ip, gap = interp_and_gap(R, "test", "train")
    ref = pd.read_parquet(find_run("baseline_A_linear_interp") / "predictions.parquet")
    chk = ip[KEY].merge(ref[KEY + ["y_hat"]], on=KEY, how="left")["y_hat"].to_numpy()
    assert np.allclose(chk, ip["y_hat"].to_numpy(), equal_nan=True), "linear interpolation differs from its run"
    gp = pd.read_parquet(find_run("model_A_grin_none_corr_ens@wape") / "predictions.parquet")
    pred = route(ip, gp, gap, tau)
    res = score(pred, d, "A", "test")
    out = save_run("model_A_route", pred, res, {
        "task": "A", "model": "route_A", "tau_min": tau, "taus": TAUS,
        "rule": "linear interpolation where the visible gap < tau, else grin_none_corr's seed ensemble",
        "parts": {"linear_interp": find_run("baseline_A_linear_interp").name,
                  "grin_none_corr_ens": find_run("model_A_grin_none_corr_ens@wape").name},
        "val_pooled_abs_error": float(grid["val_pooled_abs_error"].min()),
        "share_routed_to_interp_test": float((gap < tau).mean()), "seconds": round(time.time() - t0, 1)})
    print(f"\n{out.name}: {(gap < tau).mean():.1%} of test rows routed to linear interpolation")
    rebuild_leaderboard()

    # ---------------------------------------------------------------- significance
    sig = []
    for b in ["baseline_A_hybrid_interp_lowrank", f"model_A_{GRIN}", "model_A_grin_none_corr_ens@wape",
              "baseline_A_linear_interp"]:
        r = paired_bootstrap(out, b, "A", n=args.n, data=d)
        sig.append(r.assign(model="route_A", reference=b.split("_", 2)[2]))
    s = pd.concat(sig, ignore_index=True)
    s["verdict"] = np.where(s["ci_hi"] < 0, "model better", np.where(s["ci_lo"] > 0, "reference better",
                                                                     "not significant"))
    s.to_csv(TAB / "significance_route_taskA.csv", index=False, float_format="%.5g")
    print("\nWAPE(route_A) - WAPE(reference), 95 % day-block bootstrap CI")
    print(s[["reference", "group", "WAPE_a", "WAPE_b", "diff", "ci_lo", "ci_hi", "verdict"]].to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
