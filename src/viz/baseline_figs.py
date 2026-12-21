"""Baseline figures (Part 3): gap examples, error maps, leaderboards, error by hour, forecast
fan, Task B level vs shape, and an interactive dashboard. Entry point: scripts/viz_baselines.py.

Reads saved runs (results/runs/*_baseline_<task>_<name>/) and results/tables/baselines_task*.csv,
so nothing is refitted. Test period, seed 0 unless noted.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from src import splits as S
from src.data.load import REPO_ROOT
from src.viz import maps as Mp
from src.viz.eda import C, GRID, INK, INK2, MUTED, SURFACE, _tod_axis
from src.viz.problem import SEQ_CMAP, _sunset

RUNS = REPO_ROOT / "results" / "runs"
TAB = REPO_ROOT / "results" / "tables"
NAMES = {
    "A": ["linear_interp", "hist_avg", "seasonal_naive", "day_scaled_ha", "low_rank", "idw_sites",
          "hybrid_interp_lowrank"],
    "B": ["global_profile", "idw", "corridor", "gp_kriging"],
    "C": ["last_value", "hist_avg", "seasonal_naive", "ha_decay", "arima_residual", "pooled_ridge_ar"],
}
COL = {"linear_interp": C[1], "hist_avg": C[0], "seasonal_naive": C[3], "day_scaled_ha": C[2],
       "low_rank": C[6], "idw_sites": C[7], "hybrid_interp_lowrank": C[4],
       "global_profile": C[0], "idw": C[1], "corridor": C[2], "gp_kriging": C[6],
       "last_value": C[1], "ha_decay": C[2], "arima_residual": C[6], "pooled_ridge_ar": C[7],
       "gru_ens": C[3], "tcn_ens": C[5], "ridge_ar_l1": C[4], "route": C[2], "stack": C[2]}
# learned models shown next to the baselines where a figure supports it (Task C): per family, the
# variant with the lowest per-seed mean test WAPE among the runs trained with LOSS_C; figures use
# its seed-averaged prediction (<model>_ens@<loss> runs), since the main runs hold one per seed
LOSS_C = "wape"
GWN_VARIANTS = ("gwn_none", "gwn_movements", "gwn_full")
CLSTM_VARIANTS = ("convlstm_1x1", "convlstm_3x3", "convlstm2_1x1", "convlstm2_3x3")
FAMILIES_C = {"mlp": ("mlp",), "gru": ("gru",), "tcn": ("tcn",), "gwn": GWN_VARIANTS,
              "convlstm": CLSTM_VARIANTS}


def best_variant(variants, loss=LOSS_C) -> str | None:
    """The variant with the lowest per-seed mean test WAPE among its runs trained with `loss`."""
    from src.evaluate import find_run
    best = None
    for v in variants:
        try:
            run = find_run(f"model_C_{v}@{loss}", RUNS)
        except FileNotFoundError:
            continue
        w = json.loads((run / "metrics.json").read_text())["C_test"]["WAPE"]
        best = min(best, (w, v)) if best else (w, v)
    return best[1] if best else None


# Task A learned models: per family, the variant with the lowest pooled VALIDATION error (the
# selection criterion, val1 + val2, summed over the training seeds: comparable across variants);
# figures use its seed-averaged prediction (<variant>_ens@<loss>)
FAMILIES_A = {"unet": ("unet_1x1", "unet_3x3", "unet2_corr_1x1", "unet2_corr_3x3", "unet3d_1", "unet3d_3"),
              "grin": ("grin_none", "grin_movements", "grin_corr", "grin_none_corr")}
FAMILY_COLOR_A = {"unet": C[3], "grin": C[5]}


def best_by_validation(variants, task: str = "A", loss: str = "wape") -> str | None:
    """The variant whose latest <variant>@<loss> run has the lowest pooled validation error."""
    from src.evaluate import find_run
    best = None
    for v in variants:
        try:
            run = find_run(f"model_{task}_{v}@{loss}", RUNS)
        except FileNotFoundError:
            continue
        w = json.loads((run / "config.json").read_text())["val_pooled_abs_error"]
        best = min(best, (w, v)) if best else (w, v)
    return best[1] if best else None


def final_model(task: str) -> str | None:
    """The task's final model (results/tables/final_models.csv, chosen by validation), as a name
    run_dir understands, or None before scripts/final_models.py has run (Task B: not drawn here)."""
    p = TAB / "final_models.csv"
    if not p.exists():
        return None
    F = pd.read_csv(p)
    F = F[(F["task"] == task) & (F["component"] == "final")]
    return F["candidate"].iloc[0] if len(F) else None


def models_a(loss: str = "wape") -> list[str]:
    """Task A predictions drawn next to the baselines (seed 0): the baselines, the best variant
    (by validation) of each learned family and the final Task A model."""
    out = ["linear_interp", "hist_avg", "day_scaled_ha", "low_rank", "hybrid_interp_lowrank"]
    for vs in FAMILIES_A.values():
        b = best_by_validation(vs, "A", loss)
        if b and has_run("A", f"{b}_ens@{loss}"):
            out.append(f"{b}_ens@{loss}")
    f = final_model("A")
    if f and f not in out and has_run("A", f):
        out.append(f)
    return out


def colour(n: str) -> str:
    if n == final_model("A"):
        return C[2]
    for fam, vs in FAMILIES_A.items():
        if n.split("@")[0].removesuffix("_ens") in vs:
            return FAMILY_COLOR_A[fam]
    return COL[n]


def models_c() -> list[str]:
    """Task C learned models drawn next to the baselines: per family the best variant's seed
    ensemble, and the final Task C model (first)."""
    best = [best_variant(v) for v in FAMILIES_C.values()]
    out = [f"{g}_ens@{LOSS_C}" for g in best if g]
    f = final_model("C")
    if f and f not in out and has_run("C", f):
        out.insert(0, f)
    return out
LABEL = {"hybrid_interp_lowrank": "hybrid (interp short / low-rank long)", "ha_decay": "HA + decaying residual",
         "pooled_ridge_ar": "pooled ridge AR", "hist_avg": "historical average",
         "gru_ens": "pooled GRU (3-seed mean)", "tcn_ens": "pooled TCN (3-seed mean)",
         "mlp_ens": "pooled MLP (3-seed mean)", "ridge_ar_l1": "pooled ridge AR, absolute error",
         "route": "route_A: interp. in short gaps, GRIN correction (3-seed mean) in long (final Task A)",
         "stack": "stack of 7 forecasters", "tcn_corr_ens": "TCN correction of ridge AR (3-seed mean, final Task C)",
         "mlp_corr_ens": "MLP correction of ridge AR (3-seed mean)",
         "grin_none_corr_ens": "GRIN, no graph, hybrid correction (3-seed mean)"}


def lab(n):
    if "@" in n:
        n, loss = n.split("@", 1)
        return f"{lab(n)}, {loss.upper() if loss == 'wape' else loss} loss"
    if n.startswith("gwn_") and n.endswith("_ens"):
        return f"Graph WaveNet, graph = {n[4:-4]} (3-seed mean)"
    if n.startswith("unet") and n.endswith("_ens"):
        v = n[:-4]
        if v.startswith("unet2_corr_"):
            return f"U-Net v2 (hybrid correction), {v[11:]} (3-seed mean)"
        if v.startswith("unet3d_"):
            return f"3-D U-Net, k = {v[7:]} (3-seed mean)"
        return f"U-Net, {v[5:]} (3-seed mean)"
    if n.startswith("grin_") and n.endswith("_ens"):
        v = n[5:-4]
        return ("GRIN, movements graph, hybrid correction" if v == "corr" else f"GRIN, graph = {v}") + " (3-seed mean)"
    if n.startswith("convlstm") and n.endswith("_ens"):
        v, k = n[:-4].split("_", 1)
        return f"ConvLSTM{' v2' if v == 'convlstm2' else ''}, {k} kernel (3-seed mean)"
    return LABEL.get(n, n.replace("_", " "))


def run_dir(task, name) -> Path:
    if "@" in name:  # <model>@<loss>: the latest run of that model trained with that loss
        from src.evaluate import find_run
        try:
            return find_run(f"model_{task}_{name}", RUNS)
        except FileNotFoundError:
            raise FileNotFoundError(f"no saved run for {task}:{name}") from None
    runs = (sorted(RUNS.glob(f"*_baseline_{task}_{name}")) or sorted(RUNS.glob(f"*_model_{task}_{name}"))
            or sorted(RUNS.glob(f"*_combo_{task}_{name}")))
    runs = [r for r in runs if not json.loads((r / "config.json").read_text()).get("label")]   # relabelled runs
    if not runs:
        raise FileNotFoundError(f"no saved run for {task}:{name}; run scripts/run_baselines.py")
    return runs[-1]


def has_run(task, name) -> bool:
    try:
        run_dir(task, name)
        return True
    except FileNotFoundError:
        return False


def preds(task, name) -> pd.DataFrame:
    p = pd.read_parquet(run_dir(task, name) / "predictions.parquet")
    p["bin"] = pd.to_datetime(p["bin"])
    return p


def breakdowns(task, name) -> pd.DataFrame:
    b = pd.read_csv(run_dir(task, name) / "breakdowns.csv", low_memory=False)
    return b[(b["table"] == "breakdowns") & (b["split"] == "test")]


def table(task) -> pd.DataFrame:
    return pd.read_csv(TAB / f"baselines_task{task}.csv")


def best(task) -> str:
    t = table(task)
    o = t[(t["breakdown"] == "overall") & (t["subset"].isin(["all", "held_out_site"]))]
    key = "WAPE_norm" if task == "B" else "WAPE"
    return o.sort_values(key)["baseline"].iloc[0]


def top3(task) -> list[str]:
    t = table(task)
    o = t[(t["breakdown"] == "overall") & (t["subset"].isin(["all", "held_out_site"]))]
    key = "WAPE_oracle_scale" if task == "B" else "WAPE"
    return o.sort_values(key)["baseline"].head(3).tolist()


# ------------------------------------------------------------------ 6. gap examples
def gap_examples(d, out: Path):
    truth = d["counts_15min"].set_index(["approach_id", "bin"])
    m = S.load_gap_masks("test", 0)
    P = {n: preds("A", n).query("seed == 0").set_index(["approach_id", "bin"])["y_hat"] for n in models_a()}
    # difficulty = historical-average WAPE on the block
    k = pd.MultiIndex.from_frame(m[["approach_id", "bin"]])
    m = m.assign(y=truth.loc[k, "count"].to_numpy(), ha=P["hist_avg"].reindex(k).to_numpy())
    blk = m.groupby("block_id").agg(aid=("approach_id", "first"), start=("bin", "min"), n=("bin", "size"),
                                    L=("block_len_min", "first"), long=("is_long", "first"),
                                    err=("ha", lambda s: 0), y=("y", "sum"))
    blk["err"] = m.assign(e=(m["ha"] - m["y"]).abs()).groupby("block_id")["e"].sum() / blk["y"].clip(lower=1)
    picks = []
    for is_long in (False, True):
        g = blk[(blk["long"] == is_long) & (blk["n"] >= (2 if not is_long else 5))].sort_values("err")
        i = len(g) // 2
        picks += [g.iloc[i], g.iloc[min(i + 1, len(g) - 1)]]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    for ax, r in zip(axes.flat, picks):
        day = r["start"].normalize()
        bins = pd.date_range(day + pd.Timedelta(hours=6), periods=52, freq="15min")
        key = pd.MultiIndex.from_arrays([[r["aid"]] * 52, bins])
        t = truth.reindex(key)
        x = bins.hour + bins.minute / 60
        hid = set(m.loc[m["block_id"] == r.name, "bin"])
        hmask = np.array([b in hid for b in bins])
        y = np.where(t["observed"].fillna(False).to_numpy(bool), t["count"].to_numpy(float), np.nan)
        ax.plot(x, np.where(~hmask, y, np.nan), color=INK, lw=1.8, label="visible data")
        ax.plot(x, np.where(hmask | np.r_[hmask[1:], False] | np.r_[False, hmask[:-1]], y, np.nan),
                color=INK, lw=1.5, ls="--", label="hidden truth")
        t0 = r["start"].hour + r["start"].minute / 60
        ax.axvspan(t0, t0 + r["L"] / 60, color=GRID, alpha=0.9, lw=0, zorder=0)
        for n, p in P.items():
            v = p.reindex(key).to_numpy()
            ax.plot(x, np.where(hmask, v, np.nan), color=colour(n), lw=1.6, marker="o", ms=3, label=lab(n))
        _tod_axis(ax)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{'long' if r['long'] else 'short'} block, {int(r['L'])} min: {r['aid']}, "
                     f"{day:%a %d %b} (HA block WAPE {r['err']:.2f})", fontsize=9.5)
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("count per 15 min")
    fig.suptitle("Task A, test seed 0: median-difficulty blocks (by historical-average WAPE); "
                 "shaded = hidden window", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "gap_examples.png")
    plt.close(fig)
    return {"blocks": [int(p.name) for p in picks]}


# ------------------------------------------------------------------ 7. error maps
def _per_approach_wape():
    a_best, c_best = best("A"), best("C")
    A = breakdowns("A", a_best)
    A = A[(A["variant"] == "main") & (A["group"] == "seed=0") & (A["by"] == "approach_id")]
    B = breakdowns("B", "global_profile")
    B = B[(B["variant"] == "main") & (B["group"] == "pooled") & (B["by"] == "approach_id")
          & (B["subset"] == "held_out_site")]
    Cc = breakdowns("C", c_best)
    Cc = Cc[(Cc["variant"] == "main") & (Cc["group"] == "horizon=4") & (Cc["by"] == "approach_id")]
    return {f"Task A: {lab(a_best)} (WAPE)": A.set_index("level")["WAPE"],
            "Task B: global profile (oracle-scale WAPE)": B.set_index("level")["WAPE_oracle_scale"],
            f"Task C: {lab(c_best)}, 60 min (WAPE)": Cc.set_index("level")["WAPE"]}


def error_maps(d, out: Path):
    from src.graph.build import build_graph
    vals = _per_approach_wape()
    vmax = float(np.ceil(max(v.max() for v in vals.values()) * 10) / 10)
    norm = Normalize(0, vmax)
    nodes = Mp.nodes_merc(d)
    bounds = Mp.corridor_bounds(d)
    roads = Mp.roads_merc(d, bounds)
    G = build_graph(d, "train", "approach")[0]
    # spread approaches of one site 480 m along their heading so all of them are visible
    h = np.radians(nodes["heading_deg"].astype(float))
    nodes = nodes.assign(x=nodes["sx"] + 480 * np.sin(h), y=nodes["sy"] + 480 * np.cos(h))
    for with_edges in (False, True):
        fig, axes = plt.subplots(1, 3, figsize=(18, 8.4), layout="constrained")
        for ax, (title, v) in zip(axes, vals.items()):
            Mp.basemap(ax, bounds)
            Mp.draw_roads(ax, roads, color="#8b8a86", alpha=0.6)
            if with_edges:
                Mp.draw_edges(ax, G, nodes, color=INK, alpha=0.3, wscale=5)
            for _, r in nodes.iterrows():
                ax.plot([r["sx"], r["x"]], [r["sy"], r["y"]], color=INK2, lw=0.7, zorder=6)
            other = nodes[~nodes.index.isin(v.index)]
            ax.scatter(other["x"], other["y"], s=25, color="#d6d5d0", edgecolor=SURFACE, zorder=7)
            n = nodes.loc[v.index]
            sc = ax.scatter(n["x"], n["y"], c=v.to_numpy(), cmap=SEQ_CMAP, norm=norm, s=110,
                            edgecolor=INK, lw=0.8, zorder=9)
            for aid, r in n.iterrows():
                ax.text(r["x"] + 120, r["y"] + 60, f"{aid}\n{v[aid]:.2f}", fontsize=6.5, zorder=10,
                        bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.8))
            ax.set_title(title, fontsize=10)
        cb = fig.colorbar(sc, ax=axes, shrink=0.6)
        cb.set_label("WAPE = Σ|error| / Σ count (test, shared scale)")
        fig.suptitle("Where the best baselines fail (grey = not scored)" +
                     (" — with movement edges" if with_edges else ""), fontweight="bold")
        Mp.save(fig, out / f"error_maps{'_with_edges' if with_edges else ''}", pdf=False)
    return {k: v.round(3).to_dict() for k, v in vals.items()}


# ------------------------------------------------------------------ 8. leaderboards
def leaderboards(d, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    # A
    t = table("A")
    blk = t[t["breakdown"] == "block"]
    names = [n for n in NAMES["A"] if n in set(blk["baseline"])]
    order = t[t["breakdown"] == "overall"].set_index("baseline").loc[names, "WAPE"].sort_values().index
    ax = axes[0]
    y = np.arange(len(order))
    for k, (lvl, col, dy) in enumerate([("short (<75 min)", C[1], -0.2), ("long (>=75 min)", C[0], 0.2)]):
        g = blk[blk["level"] == lvl].set_index("baseline").loc[order]
        ax.barh(y + dy, g["WAPE"], height=0.38, xerr=g["WAPE_std"], color=col, label=lvl,
                error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.set_yticks(y, [lab(n) for n in order])
    ax.invert_yaxis()
    ax.set_xlabel("WAPE (mean ± std over 3 seeds)")
    ax.set_title("Task A: gap filling")
    ax.set_xlim(0, 0.45)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", visible=False)
    # B
    t = table("B")
    o = t[(t["breakdown"] == "overall") & (t["subset"] == "held_out_site")].set_index("baseline")
    order = o.sort_values("WAPE_oracle_scale").index
    ax = axes[1]
    y = np.arange(len(order))
    for k, (col_, lbl, c) in enumerate([("WAPE", "raw", C[3]), ("WAPE_norm", "normalised", C[0]),
                                        ("WAPE_oracle_scale", "oracle-scale", C[2])]):
        ax.barh(y + (k - 1) * 0.27, o.loc[order, col_], height=0.26, color=c, label=lbl)
    ax.set_yticks(y, [lab(n) for n in order])
    ax.invert_yaxis()
    ax.set_xlabel("WAPE")
    ax.set_title("Task B: new sites (held-out sites, pooled)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    # C
    t = table("C")
    ax = axes[2]
    for n in NAMES["C"]:
        g = t[(t["baseline"] == n) & (t["breakdown"] == "horizon")].set_index("level").reindex(["1", "2", "4"])
        ax.plot([15, 30, 60], g["WAPE"], marker="o", color=COL[n], label=lab(n))
    ax.set_xticks([15, 30, 60])
    ax.set_xlabel("horizon (min)")
    ax.set_ylabel("WAPE")
    ax.set_ylim(bottom=0)
    ax.set_title("Task C: forecasting")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.suptitle("Classical baselines on the test period (main scored bins)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "leaderboards.png")
    plt.close(fig)
    return {}


# ------------------------------------------------------------------ 9. error by hour
def error_by_hour(d, out: Path):
    sun = _sunset(pd.date_range("2026-10-18", "2026-11-04"))
    lo, hi = sun["sunset_h"].min(), sun["sunset_h"].max()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=False)
    for ax, task in zip(axes, "ABC"):
        t = table(task)
        key = "WAPE_oracle_scale" if task == "B" else "WAPE"
        sub = t["subset"].isin(["all", "held_out_site"])
        for n in top3(task):
            g = t[sub & (t["baseline"] == n) & (t["breakdown"] == "hour")].copy()
            g["h"] = g["level"].astype(int)
            g = g.sort_values("h")
            ax.plot(g["h"] + 0.5, g[key], marker="o", ms=4, color=COL[n], label=lab(n))
        ax.axvspan(lo, hi, color=C[3], alpha=0.18, lw=0, label="sunset range (test)")
        ax.set_xlim(6, 19)
        ax.set_xticks(range(6, 20, 2), [f"{h:02d}:00" for h in range(6, 20, 2)])
        ax.set_ylim(bottom=0)
        ax.set_ylabel(key.replace("_", " "))
        ax.set_title({"A": "Task A (seed mean)", "B": "Task B (oracle-scale)", "C": "Task C (pooled horizons)"}[task])
        ax.legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Error by hour of day, top 3 baselines per task (test)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "error_by_hour.png")
    plt.close(fig)
    return {"sunset_range_h": [round(lo, 2), round(hi, 2)]}


# ------------------------------------------------------------------ 10. forecast fan
def forecast_fan(d, out: Path, aid="4803-NS"):
    truth = d["counts_15min"]
    truth = truth[(truth["approach_id"] == aid) & S.in_period(truth["bin"], "test")]
    o = S.load_forecast_origins("test")
    o = o[o["approach_id"] == aid]
    day = o["target_bin"].dt.normalize().value_counts().index[0]
    tday = truth[truth["bin"].dt.normalize() == day]
    names = ["pooled_ridge_ar", "ha_decay"] + [m for m in models_c() if has_run("C", m)]
    nr = (len(names) + 1) // 2
    fig, axes = plt.subplots(nr, 2, figsize=(15, 4.8 * nr), sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(names):]:
        ax.set_visible(False)
    for ax, n in zip(axes, names):
        p = preds("C", n)
        p = p[(p["approach_id"] == aid) & (p["bin"].dt.normalize() == day)]
        x = tday["bin"].dt.hour + tday["bin"].dt.minute / 60
        ax.plot(x, tday["count"].where(tday["observed"]), color=INK, lw=2, label="truth")
        for h, col in zip([1, 2, 4], [C[0], C[2], C[1]]):
            q = p[p["horizon"] == h].sort_values("bin")
            ax.plot(q["bin"].dt.hour + q["bin"].dt.minute / 60, q["y_hat"], color=col, lw=1.4,
                    label=f"{15 * h} min ahead")
        _tod_axis(ax)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{lab(n)}: {aid}, {day:%a %d %b %Y}")
        ax.legend(loc="upper left", fontsize=8)
    for ax in axes[::2]:
        ax.set_ylabel("count per 15 min (plotted at the target time)")
    fig.tight_layout()
    fig.savefig(out / "forecast_fan.png")
    plt.close(fig)
    return {"approach": aid, "day": str(day.date())}


# ------------------------------------------------------------------ 11. Task B level vs shape
def task_b_level_vs_shape(d, out: Path):
    from src.evaluate import find_run
    p = preds("B", "global_profile")
    try:   # the same shape with the level regression's level (scripts/combine_task_b.py)
        preg = pd.read_parquet(find_run("combo_B_global_profile_x_level_reg") / "predictions.parquet")
        preg["bin"] = pd.to_datetime(preg["bin"])
    except FileNotFoundError:
        preg = None
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "test") & S.scorable(c, S.load_targets())]
    folds = S.load_folds()
    rows = []
    br = breakdowns("B", "global_profile")
    br = br[(br["variant"] == "main") & (br["group"] == "pooled") & (br["by"] == "approach_id")]
    os_ = br.set_index("level")["WAPE_oracle_scale"]
    for f in folds:
        for aid in f.scored:
            t = c[c["approach_id"] == aid]
            q = p[(p["fold"] == f.fold) & (p["approach_id"] == aid)].set_index("bin")["y_hat"]
            qr = (preg[(preg["fold"] == f.fold) & (preg["approach_id"] == aid)].set_index("bin")["y_hat"]
                  if preg is not None else pd.Series(dtype=float))
            rows.append({"approach": aid, "true_median": t["count"].median(),
                         "pred_level": q.reindex(t["bin"]).median(), "oracle_wape": os_.get(aid, np.nan),
                         "pred_level_reg": qr.reindex(t["bin"]).median() if len(qr) else np.nan})
    r = pd.DataFrame(rows)
    a = d["approaches"].set_index("approach_id")
    tr = d["counts_15min"]
    tr = tr[S.in_period(tr["bin"], "train") & tr["observed"]]
    med = tr.groupby("approach_id")["count"].median()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    lim = max(r["true_median"].max(), r["pred_level"].max(), r["pred_level_reg"].max(skipna=True) if
              r["pred_level_reg"].notna().any() else 0) * 1.1
    ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--", label="1:1")
    ax.scatter(r["true_median"], r["pred_level"], s=40 + 400 * r["oracle_wape"].fillna(0), color=C[0],
               alpha=0.75, edgecolor=SURFACE, lw=1, label="road-class level (baselines)")
    if r["pred_level_reg"].notna().any():
        for _, x in r.iterrows():
            ax.plot([x["true_median"]] * 2, [x["pred_level"], x["pred_level_reg"]], color=MUTED, lw=0.8, zorder=1)
        ax.scatter(r["true_median"], r["pred_level_reg"], s=36, marker="D", color=C[3], edgecolor=SURFACE,
                   lw=1, zorder=3, label="level regression (static facts)")
    for _, x in r.iterrows():
        ax.annotate(x["approach"], (x["true_median"], x["pred_level"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=7.5)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("true median count (test, scored bins)")
    ax.set_ylabel("predicted level (median of global-profile predictions)")
    ax.set_yscale("symlog", linthresh=50)
    ax.set_xscale("symlog", linthresh=50)
    ax.set_title("Task B: level is the problem (size = oracle-scale WAPE of the global profile)")
    ax.legend(loc="upper left", fontsize=8)
    ok = a.index.isin(med.index) & (a["lane_cameras"] > 0)
    aa = a[ok].assign(med=med)
    ax = axes[1]
    rng = np.random.default_rng(0)
    ax.scatter(aa["core_lane_cameras"] + rng.uniform(-0.12, 0.12, len(aa)), aa["med"], color=C[0], s=35)
    for aid, x in aa.iterrows():
        ax.annotate(aid, (x["core_lane_cameras"], x["med"]), xytext=(4, 2), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("core lane cameras")
    ax.set_ylabel("training median count")
    ax.set_title("median vs cameras")
    ax = axes[2]
    for rc, g in aa.groupby("road_class"):
        lanes = pd.to_numeric(g["road_lanes_osm"], errors="coerce")
        ax.scatter(lanes.fillna(0) + rng.uniform(-0.1, 0.1, len(g)), g["med"], s=35,
                   label=rc, color={"trunk": C[7], "primary": C[1], "secondary": C[3], "primary_link": C[2]}.get(rc, MUTED))
    ax.set_xlabel("OSM lanes per direction (0 = not tagged)")
    ax.set_title("median vs lanes / road class")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "task_b_level_vs_shape.png")
    plt.close(fig)
    rr = r.dropna(subset=["true_median", "pred_level"])
    rg = r.dropna(subset=["true_median", "pred_level_reg"])
    return {"spearman_true_vs_pred_level": round(float(rr[["true_median", "pred_level"]].corr("spearman").iloc[0, 1]), 2),
            "spearman_true_vs_regression_level": (round(float(rg[["true_median", "pred_level_reg"]].corr("spearman").iloc[0, 1]), 2)
                                                  if len(rg) > 2 else None),
            "spearman_median_vs_core_cameras": round(float(aa[["core_lane_cameras", "med"]].corr("spearman").iloc[0, 1]), 2)}


# ------------------------------------------------------------------ 12. dashboard
def dashboard(d, out_html: Path):
    """Self-contained HTML (plotly.js inlined): pick approach and test date; shows truth, the
    Task A mask (seed 0) with baseline fills, Task C forecasts, and a small map (no tiles)."""
    from plotly.offline import get_plotlyjs
    targets = S.load_targets()
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "test") & c["approach_id"].isin(targets)].copy()
    c["date"] = c["bin"].dt.strftime("%Y-%m-%d")
    c["t"] = c["bin"].dt.strftime("%H:%M")
    m = S.load_gap_masks("test", 0)
    A = {n: preds("A", n).query("seed == 0") for n in models_a()}
    Cp = {n: preds("C", n) for n in ["pooled_ridge_ar", "ha_decay", "hist_avg"]
          + [m for m in models_c() if has_run("C", m)]}
    data = {}
    for (aid, date), g in c.groupby(["approach_id", "date"]):
        g = g.sort_values("bin")
        rec = {"t": g["t"].tolist(),
               "y": [None if not o else float(v) for v, o in zip(g["count"], g["observed"])],
               "hidden": [], "A": {}, "C": {}}
        hb = set(m[(m["approach_id"] == aid) & (m["bin"].dt.strftime("%Y-%m-%d") == date)]["bin"])
        rec["hidden"] = [b.strftime("%H:%M") for b in sorted(hb)]
        for n, p in A.items():
            q = p[(p["approach_id"] == aid) & (p["bin"].dt.strftime("%Y-%m-%d") == date)]
            if len(q):  # aligned to the whole day; null outside hidden bins so lines break between blocks
                v = dict(zip(q["bin"].dt.strftime("%H:%M"), q["y_hat"].round(1)))
                rec["A"][n] = {"t": rec["t"], "y": [float(v[t]) if t in v else None for t in rec["t"]]}
        for n, p in Cp.items():
            q = p[(p["approach_id"] == aid) & (p["bin"].dt.strftime("%Y-%m-%d") == date)]
            for h in (1, 4):
                qq = q[q["horizon"] == h].sort_values("bin")
                if len(qq):
                    rec["C"][f"{n} h={h}"] = {"t": qq["bin"].dt.strftime("%H:%M").tolist(),
                                              "y": qq["y_hat"].round(1).tolist()}
        data.setdefault(aid, {})[date] = rec
    a = d["approaches"].set_index("approach_id")
    from src.graph.build import approach_positions
    pos = approach_positions(d["approaches"])
    roads = Mp.roads_merc(d, Mp.corridor_bounds(d), classes=("motorway", "trunk", "primary", "secondary")).to_crs(4326)
    rx, ry = [], []
    for geom in roads.geometry:
        xs, ys = geom.xy
        rx += list(xs) + [None]
        ry += list(ys) + [None]
    meta = {"approaches": {k: {"lat": float(pos.loc[k, "lat"]), "lon": float(pos.loc[k, "lon"]),
                               "site": f"{a.loc[k, 'site_id']} {a.loc[k, 'site_name']}"} for k in a.index},
            "roads": {"x": [round(v, 5) if v is not None else None for v in rx],
                      "y": [round(v, 5) if v is not None else None for v in ry]},
            "colors": {**{n: colour(n) for n in A}, **{f"{n} h={h}": c_ for n, c_ in
                                                     zip(Cp, [C[7], C[2], C[0], C[3], C[5], C[6], C[1], C[4]]) for h in (1, 4)}}}
    html = DASH_TEMPLATE.replace("/*PLOTLY*/", get_plotlyjs()).replace(
        "/*DATA*/", json.dumps(data)).replace("/*META*/", json.dumps(meta))
    out_html.write_text(html)
    return {"MB": round(out_html.stat().st_size / 1e6, 2), "approaches": len(data)}


DASH_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Baseline dashboard</title>
<script>/*PLOTLY*/</script>
<style>
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df}
@media (prefers-color-scheme: dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3a38}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:12px;align-items:center}
h1{font-size:16px;margin:0 12px 0 0} label{color:var(--ink2)} select{font:inherit;padding:2px 6px}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,1fr);gap:8px;padding:8px 16px}
.full{grid-column:1/-1} @media (max-width:800px){main{grid-template-columns:1fr}}
.note{color:var(--ink2);font-size:12px;padding:0 16px 12px}
</style></head><body>
<header><h1>Multan Road pilot: baselines and pooled models on the test period</h1>
<label>approach <select id="appr"></select></label><label>date <select id="date"></select></label></header>
<main><div id="a"></div><div id="map"></div><div id="c" class="full"></div></main>
<p class="note">Task A: grey bands = bins hidden by test mask seed 0, lines = baseline fills. Task C: forecasts plotted at the
target time (15 and 60 min ahead). Aggregated 15-min counts only. Map: OSM road geometry, no tiles (works offline).</p>
<script>
const DATA=/*DATA*/; const META=/*META*/;
const cs=getComputedStyle(document.documentElement), ink=cs.getPropertyValue('--ink').trim(), ink2=cs.getPropertyValue('--ink2').trim(), bg=cs.getPropertyValue('--bg').trim(), line=cs.getPropertyValue('--line').trim();
const base={paper_bgcolor:bg,plot_bgcolor:bg,font:{color:ink,size:12},margin:{l:50,r:10,t:36,b:36},xaxis:{gridcolor:line},yaxis:{gridcolor:line,rangemode:'tozero',title:'count per 15 min'},legend:{orientation:'h',y:-0.18}};
const apprSel=document.getElementById('appr'), dateSel=document.getElementById('date');
Object.keys(DATA).sort().forEach(a=>apprSel.add(new Option(a,a)));
function fillDates(){const a=apprSel.value; dateSel.innerHTML=''; Object.keys(DATA[a]).sort().forEach(d=>dateSel.add(new Option(d,d)));
  const withMask=Object.keys(DATA[a]).find(d=>DATA[a][d].hidden.length); if(withMask) dateSel.value=withMask;}
function draw(){const a=apprSel.value, d=dateSel.value, r=DATA[a][d];
  const shapes=r.hidden.map(t=>({type:'rect',xref:'x',yref:'paper',x0:t,x1:t,y0:0,y1:1,line:{width:14,color:'rgba(150,150,150,0.25)'}}));
  const ta=[{x:r.t,y:r.y,name:'truth',mode:'lines',line:{color:ink,width:2}}];
  for(const [n,v] of Object.entries(r.A)) ta.push({x:v.t,y:v.y,name:n,mode:'markers+lines',line:{color:META.colors[n],width:1.5},marker:{size:5}});
  Plotly.react('a',ta,{...base,title:{text:`Task A gap filling: ${a}, ${d}`,font:{size:13}},shapes,height:380});
  const tc=[{x:r.t,y:r.y,name:'truth',mode:'lines',line:{color:ink,width:2}}];
  for(const [n,v] of Object.entries(r.C)) tc.push({x:v.t,y:v.y,name:n,mode:'lines',line:{color:META.colors[n],width:1.4,dash:n.endsWith('h=4')?'dot':'solid'}});
  Plotly.react('c',tc,{...base,title:{text:`Task C forecasts: ${a}, ${d}`,font:{size:13}},height:340});
  const ids=Object.keys(META.approaches), sel=META.approaches[a];
  Plotly.react('map',[{x:META.roads.x,y:META.roads.y,mode:'lines',line:{color:line,width:1},hoverinfo:'skip',showlegend:false},
    {x:ids.map(k=>META.approaches[k].lon),y:ids.map(k=>META.approaches[k].lat),text:ids,mode:'markers',marker:{size:7,color:ink2},hovertemplate:'%{text}<extra></extra>',showlegend:false},
    {x:[sel.lon],y:[sel.lat],text:[a],mode:'markers+text',textposition:'top right',marker:{size:16,color:'#e34948',line:{color:bg,width:2}},showlegend:false}],
    {...base,title:{text:sel.site,font:{size:12}},height:380,xaxis:{visible:false},yaxis:{visible:false,scaleanchor:'x',scaleratio:1.17},margin:{l:5,r:5,t:36,b:5}});}
apprSel.onchange=()=>{fillDates();draw()}; dateSel.onchange=draw; fillDates(); draw();
</script></body></html>"""


FIGS = {"gap_examples": gap_examples, "error_maps": error_maps, "leaderboards": leaderboards,
        "error_by_hour": error_by_hour, "forecast_fan": forecast_fan,
        "task_b_level_vs_shape": task_b_level_vs_shape}
