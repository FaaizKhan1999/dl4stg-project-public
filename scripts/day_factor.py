"""Shared day-factor analysis (no model): do the target approaches share day-to-day level swings?

    python scripts/day_factor.py

Training period only (6 Sep - 10 Oct), target approaches (targets.json), main-scorable bins
(observed, not dark, not low light):
  d(i, day) = log( sum of observed counts / sum of the approach's HA over the same bins ),
  HA = approach x is_sunday x slot mean over the training period (build_features, as every
  baseline); days with at least MIN_SHARE of the day's non-dark, non-low-light bins observed only.
Then each approach's mean factor is removed (z = d - mean_day d), and
  1. correlations between approaches of z over their common days (pairs with >= MIN_COMMON days):
     every pair, the mean and the median, next to the 0.11 median bin-level residual correlation
     (docs/notes/eda-pilot.md);
  2. variance explained by one shared day factor: rank-1 iterative PCA of the approach x day
     matrix (missing cells imputed from the current rank-1 fit until convergence), share of the
     sum of squares of the observed cells, against a permutation null (each approach's values
     shuffled over its own days, N_PERM times: what a rank-1 fit explains with no shared day
     structure); plus the first eigenvalue's share of the pairwise correlation matrix;
  3. leave-one-site-out (sites grouped as the Task B folds, 4712 with 4713): a site's z predicted
     by the mean z of the approaches at the other sites on the same day; R^2 = 1 - SSE / sum z^2,
     with slope 1 and with the least-squares slope (in-sample for the slope);
  4. Task B check on the test period (global-profile baseline, its saved test predictions): each
     held-out approach's prediction is multiplied by a day factor, (a) ORACLE: its own true day
     factor (sum of truth / sum of prediction over its main-scored bins of that day), with its mean
     over the test days removed so the level is untouched, and (b) PLUG-IN: exp of the mean
     centred day factor of the fold's VISIBLE target approaches that day (their counts are model
     inputs in Task B; centred with their training-period mean factor). WAPE, WAPE_norm and
     WAPE_oracle_scale before / after (src.evaluate.score).
  5. figure: centred daily factors per approach, with the shared factor (rank-1 fit: day score x
     mean loading) on top -> results/figures/analysis/day_factor.png
Tables: results/tables/day_factor_*.csv, numbers: results/tables/day_factor_summary.json.
"""
import json
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.data.features import build_features  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, score  # noqa: E402
from src.viz.eda import C, MUTED  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"
FIG = REPO_ROOT / "results" / "figures" / "analysis"
MIN_SHARE = 0.5
MIN_COMMON = 10
N_PERM = 200
BIN_LEVEL_RESID_CORR = 0.11


def day_factors(d, F, period: str, approaches) -> pd.DataFrame:
    """approach_id, date, share, factor (log observed / HA) on days with share >= MIN_SHARE."""
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], period) & c["approach_id"].isin(approaches) & ~c["dark"] & ~c["low_light"]].copy()
    c["date"] = c["bin"].dt.tz_convert(S.TZ).dt.date
    c["obs"] = c["observed"].astype(bool) & c["count"].notna()
    c["ha"] = F.ha(c["approach_id"].to_numpy(), pd.DatetimeIndex(c["bin"]))
    o = c[c["obs"]]
    g = o.groupby(["approach_id", "date"]).agg(y=("count", "sum"), ha=("ha", "sum"), n_obs=("count", "size"))
    n = c.groupby(["approach_id", "date"]).size().rename("n_bins")
    g = g.join(n, how="right").fillna({"n_obs": 0})
    g["share"] = g["n_obs"] / g["n_bins"]
    g = g[(g["share"] >= MIN_SHARE) & (g["y"] > 0) & (g["ha"] > 0)]
    g["factor"] = np.log(g["y"] / g["ha"])
    return g.reset_index()


def rank1_pca(Z: np.ndarray, iters: int = 500, tol: float = 1e-10):
    """Rank-1 fit of Z (NaN = missing) by iterative imputation; returns (loadings u, scores v,
    variance explained over the observed cells)."""
    obs = np.isfinite(Z)
    X = np.where(obs, Z, 0.0)
    prev = np.inf
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        fit = s[0] * np.outer(U[:, 0], Vt[0])
        X = np.where(obs, Z, fit)
        sse = float(((Z - fit)[obs] ** 2).sum())
        if abs(prev - sse) < tol * max(sse, 1):
            break
        prev = sse
    u, v = U[:, 0] * np.sqrt(s[0]), Vt[0] * np.sqrt(s[0])
    if u.mean() < 0:
        u, v = -u, -v
    return u, v, 1 - sse / float((Z[obs] ** 2).sum())


def main():
    warnings.simplefilter("ignore")
    d = load_pilot()
    inp = S.model_inputs(d, "C")
    F = build_features(inp, "train")
    targets = list(S.load_targets())
    a = d["approaches"].set_index("approach_id")
    fold_of = {s: f.fold for f in S.load_folds() for s in f.sites}
    site = {x: fold_of.get(int(a.loc[x, "site_id"])) for x in targets}

    f = day_factors(d, F, "train", targets)
    f["z"] = f["factor"] - f.groupby("approach_id")["factor"].transform("mean")
    Z = f.pivot(index="approach_id", columns="date", values="z")
    f.to_csv(TAB / "day_factor_train.csv", index=False, float_format="%.5g")
    summ = {"approaches": int(Z.shape[0]), "days": int(Z.shape[1]), "cells_used": int(Z.notna().sum().sum()),
            "cells_possible": int(Z.size), "min_share_observed": MIN_SHARE,
            "sd_daily_factor_median_over_approaches": float(f.groupby("approach_id")["z"].std().median())}

    # 1. correlations
    corr = Z.T.corr(min_periods=MIN_COMMON)
    common = Z.notna().astype(int) @ Z.notna().astype(int).T
    pairs = []
    ids = list(Z.index)
    for i, p in enumerate(ids):
        for q in ids[i + 1:]:
            pairs.append({"a": p, "b": q, "same_site": site[p] == site[q], "n_common_days": int(common.loc[p, q]),
                          "corr_day_factor": corr.loc[p, q]})
    P = pd.DataFrame(pairs)
    P.to_csv(TAB / "day_factor_pairs.csv", index=False, float_format="%.4g")
    ok = P["corr_day_factor"].notna()
    diff = P[ok & ~P["same_site"]]
    summ.update({"pairs": int(ok.sum()), "corr_mean": float(P.loc[ok, "corr_day_factor"].mean()),
                 "corr_median": float(P.loc[ok, "corr_day_factor"].median()),
                 "corr_mean_different_sites": float(diff["corr_day_factor"].mean()),
                 "corr_median_different_sites": float(diff["corr_day_factor"].median()),
                 "share_pairs_positive": float((P.loc[ok, "corr_day_factor"] > 0).mean()),
                 "bin_level_residual_corr_median": BIN_LEVEL_RESID_CORR})

    # 2. one shared factor
    u, v, ve = rank1_pca(Z.to_numpy(float))
    ev = np.linalg.eigvalsh(corr.fillna(0).to_numpy())     # pairwise correlation matrix
    # null: each approach's observed z permuted over its own days (no shared day structure)
    rng = np.random.default_rng(0)
    Zn = Z.to_numpy(float)
    null, null_eig, null_corr = [], [], []
    for _ in range(N_PERM):
        Zp = Zn.copy()
        for r in range(len(Zp)):
            o = np.isfinite(Zp[r])
            Zp[r, o] = rng.permutation(Zp[r, o])
        null.append(rank1_pca(Zp)[2])
        cp = pd.DataFrame(Zp, index=Z.index).T.corr(min_periods=MIN_COMMON).fillna(0).to_numpy()
        e = np.linalg.eigvalsh(cp)
        null_eig.append(e.max() / e.clip(min=0).sum())
        null_corr.append(cp[np.triu_indices(len(cp), 1)].mean())
    summ.update({"pc1_eig_share_null_mean": float(np.mean(null_eig)),
                 "pc1_eig_share_null_p95": float(np.quantile(null_eig, 0.95)),
                 "corr_mean_null_mean": float(np.mean(null_corr)),
                 "corr_mean_null_p95": float(np.quantile(null_corr, 0.95))})
    summ.update({"pc1_variance_explained_null_mean": float(np.mean(null)),
                 "pc1_variance_explained_null_p95": float(np.quantile(null, 0.95)),
                 "pc1_null_permutations": N_PERM})
    summ.update({"pc1_variance_explained": float(ve),
                 "pc1_eig_share_of_corr_matrix": float(ev.max() / ev.clip(min=0).sum()),
                 "pc1_loadings_positive": int((u > 0).sum())})
    shared = pd.Series(v * u.mean(), index=Z.columns)       # on the factor scale (mean loading)

    # 3. leave one site out
    rows = []
    for s_ in sorted(set(site.values())):
        mine = [x for x in ids if site[x] == s_]
        other = Z.loc[[x for x in ids if site[x] != s_]].mean()     # per day, NaN-skipping
        for x in mine:
            zz = Z.loc[x]
            okd = zz.notna() & other.notna()
            y, m = zz[okd].to_numpy(), other[okd].to_numpy()
            b = float((y * m).sum() / (m * m).sum()) if (m * m).sum() > 0 else 0.0
            rows.append({"approach_id": x, "fold": s_, "days": int(okd.sum()), "ss": float((y ** 2).sum()),
                         "sse_slope1": float(((y - m) ** 2).sum()), "sse_ols": float(((y - b * m) ** 2).sum()),
                         "slope": b, "corr": float(np.corrcoef(y, m)[0, 1]) if len(y) > 2 else np.nan})
    L = pd.DataFrame(rows)
    L["R2_slope1"] = 1 - L["sse_slope1"] / L["ss"]
    L["R2_ols"] = 1 - L["sse_ols"] / L["ss"]
    L.to_csv(TAB / "day_factor_loso.csv", index=False, float_format="%.4g")
    summ.update({"loso_R2_slope1_pooled": float(1 - L["sse_slope1"].sum() / L["ss"].sum()),
                 "loso_R2_ols_pooled": float(1 - L["sse_ols"].sum() / L["ss"].sum()),
                 "loso_R2_ols_median_approach": float(L["R2_ols"].median()),
                 "loso_corr_median_approach": float(L["corr"].median())})

    # 4. Task B check (test period, global-profile baseline)
    run = find_run("baseline_B_global_profile")
    p = pd.read_parquet(run / "predictions.parquet")
    base = score(p, d, "B", "test")["headline"]
    t = d["counts_15min"]
    t = t[S.in_period(t["bin"], "test")]
    main = t[t["observed"].astype(bool) & ~t["dark"] & ~t["low_light"] & t["approach_id"].isin(targets)]
    tr = main[["approach_id", "bin", "count"]].copy()
    tr["date"] = tr["bin"].dt.tz_convert(S.TZ).dt.date
    p["date"] = p["bin"].dt.tz_convert(S.TZ).dt.date
    # (a) oracle: own true day factor, its mean over test days removed
    j = p.merge(tr[["approach_id", "bin", "count"]], on=["approach_id", "bin"], how="inner")
    g = j.groupby(["fold", "approach_id", "date"]).agg(y=("count", "sum"), yh=("y_hat", "sum"))
    g = g[(g["y"] > 0) & (g["yh"] > 0)]
    g["lf"] = np.log(g["y"] / g["yh"])
    g["lf"] -= g.groupby(level=["fold", "approach_id"])["lf"].transform("mean")
    po = p.merge(g["lf"].reset_index(), on=["fold", "approach_id", "date"], how="left")
    po["y_hat"] = po["y_hat"] * np.exp(po["lf"].fillna(0.0))
    # (b) plug-in: the fold's visible target approaches' centred factor (training-mean removed)
    tf = day_factors(d, F, "test", targets)
    mean_tr = f.groupby("approach_id")["factor"].mean()
    tf["z"] = tf["factor"] - tf["approach_id"].map(mean_tr)
    tf = tf[tf["z"].notna()]
    rows = []
    for fo in S.load_folds():
        vis = tf[~tf["approach_id"].isin(fo.held_out) & (tf["approach_id"] != S.NEW_CAMERA)]
        for day, z in vis.groupby("date")["z"].mean().items():
            rows.append({"fold": fo.fold, "date": day, "plug": z})
    PL = pd.DataFrame(rows)
    pp = p.merge(PL, on=["fold", "date"], how="left")
    pp["y_hat"] = pp["y_hat"] * np.exp(pp["plug"].fillna(0.0))
    out = []
    for name, q in [("global profile", p), ("x oracle day factor (own, level kept)", po),
                    ("x plug-in day factor (visible sites)", pp)]:
        h = score(q.drop(columns=[c for c in ("date", "lf", "plug") if c in q]), d, "B", "test")["headline"]
        out.append({"variant": name, **{k: h[k] for k in ("WAPE", "WAPE_norm", "WAPE_oracle_scale", "MAE")}})
    B = pd.DataFrame(out)
    for k in ("WAPE", "WAPE_norm", "WAPE_oracle_scale"):
        B[f"{k}_change"] = B[k] - base[k]
    B.to_csv(TAB / "day_factor_taskB.csv", index=False, float_format="%.5g")
    summ["taskB"] = B.set_index("variant").round(4).to_dict(orient="index")
    # how well does the plug-in factor track the held-out approaches' own (oracle) factor?
    gg = g.reset_index().merge(PL, on=["fold", "date"], how="inner")
    summ["taskB_corr_plugin_vs_oracle_factor"] = float(np.corrcoef(gg["lf"], gg["plug"] - gg.groupby(
        ["fold", "approach_id"])["plug"].transform("mean"))[0, 1])
    (TAB / "day_factor_summary.json").write_text(json.dumps(summ, indent=2, default=str))

    # 5. figure
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    dates = pd.to_datetime(list(Z.columns))
    for i, x in enumerate(Z.index):
        ax.plot(dates, Z.loc[x].to_numpy(float), color=C[0], alpha=0.25, lw=1,
                label="approach (centred)" if i == 0 else None)
    ax.plot(dates, shared.to_numpy(), color=C[1], lw=2.5, label="shared factor (rank-1 fit)")
    sun = [dt for dt in dates if dt.dayofweek == 6]
    for dt in sun:
        ax.axvline(dt, color=MUTED, lw=0.8, ls=":", zorder=0)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylabel("daily factor, log(observed / HA), centred")
    ax.set_title(f"Daily level factors of the {Z.shape[0]} target approaches, training period (dotted: Sundays)\n"
                 f"mean pairwise correlation {summ['corr_mean']:.2f} (null {summ['corr_mean_null_mean']:.2f}); "
                 f"rank-1 fit explains {ve:.0%} of the variance ({np.mean(null):.0%} with no shared days)")
    ax.legend(loc="lower left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "day_factor.png", dpi=150)

    pd.set_option("display.width", 200)
    print(json.dumps({k: v for k, v in summ.items() if k != "taskB"}, indent=2, default=str))
    print(B.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(L[["approach_id", "fold", "days", "slope", "corr", "R2_slope1", "R2_ols"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
