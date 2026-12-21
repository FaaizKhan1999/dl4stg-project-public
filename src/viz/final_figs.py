"""Final-results figures (chunk 9): report style (Times, white background, single column, 3.5 in
wide, text >= 7 pt), aggregates only. Output: results/figures/final/<name>_1col.{pdf,png}.

    ingredients      waterfall of the steps that made the gain (Task C; Task A below), with the
                     95 % CI of each step's difference
    spatial_forest   every spatial ablation (with - without spatial information), CI, by task
    gap_length       Task A WAPE by gap length: interpolation, day-scaled HA, hybrid, final model
    horizon          Task C WAPE vs horizon: HA + residual, ridge_ar_l1, tcn@wape, tcn_corr, final
    count_maps       estimated counts on the road map, one weekday at 08:30 and 16:00: Task A view
                     (observed; the final Task A model where hidden) and Task B view (every target
                     approach predicted by the final Task B model with its site held out)
    error_maps       per-approach WAPE of each task's final model on the road map
Reads results/tables/summary_*.csv and final_models.csv (scripts/summary_tables.py,
scripts/final_models.py) and saved runs.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from src import splits as S
from src.data.load import REPO_ROOT
from src.evaluate import RUNS_DIR, find_run
from src.viz.eda import C, INK, INK2, MUTED
from src.viz.report_style import WHITE, report_style

OUT = REPO_ROOT / "results" / "figures" / "final"
TAB = REPO_ROOT / "results" / "tables"
WIDTH = 3.5
MIN_PT = 7.0
HELPS, HURTS, NEUTRAL = C[2], C[7], MUTED
FONT_HEAD = 8.0
SHORT_SPATIAL = {"Graph WaveNet: movements vs no graph": "Graph WaveNet, movements",
                 "Graph WaveNet: movements + adaptive vs no graph": "Graph WaveNet, movements + adaptive",
                 "ConvLSTM v1: 3x3 vs 1x1": "ConvLSTM v1, 3x3 vs 1x1 (Huber)",
                 "ConvLSTM v2: 3x3 vs 1x1": "ConvLSTM v2, 3x3 vs 1x1",
                 "GRIN: movements vs no graph": "GRIN, movements graph",
                 "U-Net v1: 3x3 vs 1x1": "U-Net v1, 3x3 vs 1x1",
                 "U-Net v2 (hybrid correction): 3x3 vs 1x1": "U-Net v2 (correction), 3x3 vs 1x1",
                 "3-D U-Net: k = 3 vs k = 1": "3-D U-Net, k = 3 vs 1",
                 "IGNNK: distance x heading graph vs uniform": "IGNNK, distance graph"}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#dbe9fa", "#86b6ef", "#2a78d6", "#184f95", "#0b2a52"])
GAP_LEN = {"15-30": "15-60", "45-60": "15-60", "75-120": "60-120", "135-240": "120-240",
           "255-480": "240+", "495-780": "240+"}
GAP_ORDER = ["15-60", "60-120", "120-240", "240+"]


def _save(fig, name) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    w = fig.get_size_inches()[0]
    assert abs(w - WIDTH) < 1e-6, f"{name}: width {w} in"
    fig.savefig(OUT / f"{name}_1col.pdf", facecolor="white", transparent=False)
    fig.savefig(OUT / f"{name}_1col.png", dpi=300, facecolor="white", transparent=False)
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    plt.close(fig)
    return {"file": f"results/figures/final/{name}_1col.pdf", "min_font_pt": min(sizes)}


def final_runs() -> dict:
    F = pd.read_csv(TAB / "final_models.csv")
    F = F[F["component"] == "final"].set_index("task")
    return {t: (F.loc[t, "candidate"], F.loc[t, "run"]) for t in F.index}


_RESCORED: dict = {}


def _rescored(run: str, task: str) -> pd.DataFrame:
    """Breakdowns of a run's saved test predictions scored with the current score() (for runs
    saved before a breakdown existed); learned runs: per training seed, then averaged."""
    if run not in _RESCORED:
        from src.data.load import load_pilot
        from src.evaluate import mean_over_seeds, score
        d = load_pilot()
        p = pd.read_parquet(RUNS_DIR / run / "predictions.parquet")
        col = {"A": "train_seed", "B": "train_seed", "C": "seed"}[task]
        if col in p and p[col].notna().any():
            seeds = sorted(p[col].dropna().unique())
            res = mean_over_seeds([score(p[p[col] == s_].drop(columns=col) if task != "C" else p[p[col] == s_], d, task,
                                         "test") for s_ in seeds], [int(s_) for s_ in seeds])
        else:
            res = score(p, d, task, "test")
        _RESCORED[run] = res["breakdowns"].assign(table="breakdowns")
    return _RESCORED[run]


def run_breakdown(run: str, by: str, task: str, subset=None) -> pd.DataFrame:
    """Main-variant breakdown of a saved run by `by` (Task A: pooled over the mask seeds; others:
    the pooled group): level, WAPE, MAE, n. A run saved before that breakdown existed is
    rescored from its predictions."""
    b = pd.read_csv(RUNS_DIR / run / "breakdowns.csv", low_memory=False)
    b = b[(b["table"] == "breakdowns") & (b["variant"] == "main") & (b["by"] == by)]
    if b.empty:
        b = _rescored(run, task)
        b = b[(b["variant"] == "main") & (b["by"] == by)]
    if subset is not None:
        b = b[b["subset"] == subset]
    b = b[b["group"].str.startswith("seed=")] if task == "A" else b[b["group"] == "pooled"]
    b = b.copy()
    b["ae"] = b["MAE"] * b["n"]
    b["y"] = b["ae"] / b["WAPE"]
    lv = b["level"].astype(str)
    if by == "block_len":
        lv = lv.map(GAP_LEN).fillna(lv)
    g = b.assign(level=lv).groupby("level")[["ae", "y", "n"]].sum()
    out = pd.DataFrame({"WAPE": g["ae"] / g["y"], "MAE": g["ae"] / g["n"], "n": g["n"] / (3 if task == "A" else 1)})
    for k in ("WAPE_norm", "WAPE_oracle_scale"):
        if k in b:
            out[k] = b.groupby(lv)[k].first()
    return out.reset_index()


def nice(name: str) -> str:
    return {"route": "route_A", "stack": "stack", "hybrid_interp_lowrank": "hybrid", "ha_decay": "HA + residual",
            "ridge_ar_l1": "ridge AR (abs. error)", "tcn@wape": "TCN (WAPE)", "tcn_corr@wape": "TCN correction",
            "linear_interp": "linear interp.", "day_scaled_ha": "day-scaled HA",
            "global_profile": "global profile", "tcn_corr_ens@wape": "TCN correction, 3-seed mean (final)",
            "grin_none_corr_ens@wape": "GRIN correction, 3-seed mean",
            "ignnk_dist_ens@wape": "IGNNK, distance graph, 3-seed mean"}.get(name, name.replace("_", " "))


SHORT_STEP = {"ridge AR (squared error)": "ridge AR",
              "ridge AR, absolute error (ridge_ar_l1): loss": "+ absolute-error loss",
              "pooled TCN, Huber loss": "TCN, Huber loss",
              "pooled TCN, WAPE loss: loss": "+ WAPE loss",
              "TCN correction of ridge_ar_l1 (tcn_corr): correction": "+ ridge correction",
              "stack (7 members)": "stack (7 members)",
              "hybrid (interp short / low-rank long)": "hybrid baseline",
              "GRIN, no graph (grin_none)": "GRIN (no graph)",
              "GRIN hybrid correction (grin_none_corr)": "+ hybrid correction",
              "route_A (interp < tau, GRIN-corr ensemble >= tau)": "route_A"}


# ------------------------------------------------------------------ 1. ingredients
def ingredients(d=None) -> dict:
    I = pd.read_csv(TAB / "summary_ingredients.csv")
    tasks = [("C", "Task C, forecasting"), ("A", "Task A, gap filling")]
    n = {t: (I["task"] == t).sum() for t, _ in tasks}
    with report_style():
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 0.42 * (n["C"] + n["A"]) + 1.0), layout="constrained",
                                 gridspec_kw={"height_ratios": [n["C"], n["A"]]})
        for ax, (t, title) in zip(axes, tasks):
            g = I[I["task"] == t].reset_index(drop=True)
            y = np.arange(len(g))
            for i, r in g.iterrows():
                if i == 0:
                    ax.plot([r["WAPE"]], [i], marker="|", ms=9, color=INK, mew=1.4)
                    continue
                prev = g.loc[i - 1, "WAPE"]
                col = HELPS if r["ci_hi"] < 0 else HURTS if r["ci_lo"] > 0 else NEUTRAL
                ax.barh(i, r["WAPE"] - prev, left=prev, height=0.55, color=col, edgecolor=WHITE, lw=0.5)
                ax.errorbar(prev + r["diff_vs_previous"], i, xerr=[[r["diff_vs_previous"] - r["ci_lo"]],
                                                                  [r["ci_hi"] - r["diff_vs_previous"]]],
                            fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
                ax.plot([prev, prev], [i - 1.3, i + 0.3], color=MUTED, lw=0.5, ls=":")
            prev = g["WAPE"].shift(1)
            ends = pd.concat([g["WAPE"], prev + g["ci_lo"], prev + g["ci_hi"]]).dropna()
            lo, hi = ends.min(), ends.max()
            pad = (hi - lo) * 0.06
            ax.set_xlim(lo - pad, hi + 5 * pad)
            for i, r in g.iterrows():
                right = max(r["WAPE"], prev[i] if i else r["WAPE"], (prev[i] + r["ci_hi"]) if i else r["WAPE"])
                ax.text(right + pad * 0.4, i, f"{r['WAPE']:.4f}", fontsize=MIN_PT, color=INK2, ha="left", va="center")
            ax.set_yticks(y, [SHORT_STEP.get(s_, s_) for s_ in g["label"]])
            ax.invert_yaxis()
            ax.set_title(title, loc="left")
            ax.tick_params(axis="y", length=0)
        axes[-1].set_xlabel("test WAPE (whisker: 95-percent CI of the step)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (HELPS, HURTS, NEUTRAL)]
        fig.legend(handles, ["better (CI < 0)", "worse (CI > 0)", "not significant"], loc="outside lower center",
                   ncol=3, frameon=False, handlelength=1.0, columnspacing=0.8)
        return _save(fig, "ingredients")


# ------------------------------------------------------------------ 2. spatial forest plot
def spatial_forest(d=None) -> dict:
    Sp = pd.read_csv(TAB / "summary_spatial.csv")
    order = [("A", "Task A (gap filling)"), ("B", "Task B (new sites)"), ("C", "Task C (forecasting)")]
    rows, ticks, labels, heads = [], [], [], []
    y = 0
    for t, title in order:
        g = Sp[Sp["task"] == t]
        heads.append((y, title))
        ticks.append(y)
        labels.append(title)
        y += 1
        for _, r in g.iterrows():
            lab = SHORT_SPATIAL.get(r["comparison"], r["comparison"]) + (
                f" ({'norm.' if r['metric'] == 'WAPE_norm' else 'oracle'})" if t == "B" else "")
            if isinstance(r.get("note"), str) and r["note"].startswith("not fully"):
                lab += "*"
            rows.append((y, r))
            ticks.append(y)
            labels.append(lab)
            y += 1
        y += 0.4
    with report_style():
        fig, ax = plt.subplots(figsize=(WIDTH, 0.21 * y + 0.9), layout="constrained")
        for yy, r in rows:
            col = HELPS if r["ci_hi"] < 0 else HURTS if r["ci_lo"] > 0 else NEUTRAL
            ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=col, lw=1.2)
            ax.plot(r["diff"], yy, marker="s" if r["representation"] == "grid" else "o", ms=4, color=col,
                    mec=WHITE, mew=0.5)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_yticks(ticks, labels)
        heads_y = {yy for yy, _ in heads}
        for tl, yy in zip(ax.get_yticklabels(), ticks):
            if yy in heads_y:
                tl.set_fontweight("bold")
                tl.set_fontsize(FONT_HEAD)
        ax.set_ylim(y - 0.4, -0.8)
        ax.tick_params(axis="y", length=0, labelsize=MIN_PT)
        ax.set_xlabel("WAPE with − without spatial information\n(< 0: spatial information helps)")
        handles = [Line2D([], [], color=HELPS, marker="o", lw=1.2, ms=4), Line2D([], [], color=HURTS, marker="o", lw=1.2, ms=4),
                   Line2D([], [], color=NEUTRAL, marker="o", lw=1.2, ms=4),
                   Line2D([], [], color=INK2, marker="s", ls="", ms=4), Line2D([], [], color=INK2, marker="o", ls="", ms=4)]
        fig.legend(handles, ["helps", "hurts", "not significant", "grid", "graph"], loc="outside lower center", ncol=5,
                   frameon=False, handlelength=1.2, columnspacing=0.6, handletextpad=0.3)
        return _save(fig, "spatial_forest")


# ------------------------------------------------------------------ 3. gap length (Task A)
def gap_length(d=None) -> dict:
    name, run = final_runs()["A"]
    series = [("linear_interp", find_run("baseline_A_linear_interp").name, C[1]),
              ("day_scaled_ha", find_run("baseline_A_day_scaled_ha").name, C[3]),
              ("hybrid_interp_lowrank", find_run("baseline_A_hybrid_interp_lowrank").name, C[0]),
              (name, run, C[2])]
    with report_style():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
        x = np.arange(len(GAP_ORDER))
        for n_, r, col in series:
            b = run_breakdown(r, "block_len", "A").set_index("level").reindex(GAP_ORDER)
            ax.plot(x, b["WAPE"], marker="o", ms=4, lw=1.4 if n_ == name else 1.1, color=col, label=nice(n_),
                    mec=WHITE, mew=0.6)
        ax.set_xticks(x, [f"{g} min" for g in GAP_ORDER])
        ax.set_xlabel("length of the hidden block")
        ax.set_ylabel("test WAPE")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="lower right", ncol=2, columnspacing=0.8, handlelength=1.5)
        return _save(fig, "gap_length")


# ------------------------------------------------------------------ 4. horizon (Task C)
def horizon(d=None) -> dict:
    name, run = final_runs()["C"]
    series = [("ha_decay", "baseline_C_ha_decay", C[3]), ("ridge_ar_l1", "baseline_C_ridge_ar_l1", C[1]),
              ("tcn@wape", "model_C_tcn@wape", C[0]), ("tcn_corr@wape", "model_C_tcn_corr@wape", C[6])]
    if name not in [s[0] for s in series]:
        series.append((name, run, C[2]))
    with report_style():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
        hz = [15, 30, 60]
        for n_, r, col in series:
            h = json.loads((find_run(r) / "metrics.json").read_text())["C_test"]
            v = [h[f"WAPE_h{k}"] for k in (1, 2, 4)]
            sd = [h.get(f"WAPE_h{k}_seed_std", np.nan) for k in (1, 2, 4)]
            ax.errorbar(hz, v, yerr=None if np.isnan(sd).all() else sd, marker="o", ms=4, lw=1.4 if n_ == name else 1.1,
                        color=col, label=nice(n_), mec=WHITE, mew=0.6, capsize=1.5, elinewidth=0.7)
        ax.set_xticks(hz, ["15 min", "30 min", "60 min"])
        ax.set_xlabel("forecast horizon")
        ax.set_ylabel("test WAPE")
        ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.5)
        return _save(fig, "horizon")


# ------------------------------------------------------------------ 5. maps
def _map_ctx(d):
    from src.viz import maps as Mp
    nodes = Mp.nodes_merc(d)
    h = np.radians(nodes["heading_deg"].astype(float))
    nodes = nodes.assign(x=nodes["sx"] + 420 * np.sin(h), y=nodes["sy"] + 420 * np.cos(h))
    return nodes, Mp.corridor_bounds(d, pad_m=700)


def _draw_map(ax, d, nodes, bounds):
    from src.viz.report_figs import white_map
    white_map(ax, d, bounds, scale=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for _, r in nodes.iterrows():
        ax.plot([r["sx"], r["x"]], [r["sy"], r["y"]], color=MUTED, lw=0.4, zorder=3)


def _seed_mean(p: pd.DataFrame, key) -> pd.Series:
    if "train_seed" in p and p["train_seed"].notna().any():
        return p.groupby(key)["y_hat"].mean()
    return p.set_index(key)["y_hat"]


MAP_TIMES = ("08:30", "16:00")      # 16:00 is before dusk on every test day


def _map_rows(aids, bins) -> pd.DataFrame:
    return pd.DataFrame([(a, b) for a in aids for b in bins], columns=["approach_id", "bin"])


def map_estimates_a(d, bins) -> pd.Series:
    """route_A (tau from its run) for every target approach at `bins`, with test mask seed 0 as the
    inputs: linear interpolation where the visible gap is short, the GRIN-correction ensemble
    (the 3 saved final-fit models) otherwise. For the map only; never scored."""
    from src.baselines import gap_filling as GF
    from src.models import experiments as X
    from src.models.intervals import load_frozen
    from src.models.select import Runner
    R = Runner(d, "A")
    inp, F, _ = R.ctx("test", 0)
    rows = _map_rows(S.load_targets(), bins)
    g = []
    for s in (0, 1, 2):
        m, _ = load_frozen("A", "grin_none_corr@wape", s, inp, F, "train")
        g.append(m.predict(inp, F, rows, seed=0))
    grin = g[0].assign(y_hat=np.mean([x["y_hat"].to_numpy() for x in g], axis=0))
    interp = GF.LinearInterpolation().fit(inp, F, "train").predict(inp, F, rows, seed=0)
    tau = json.loads((find_run("model_A_route") / "config.json").read_text())["tau_min"]
    r = X.route(interp, grin, GF.visible_gap_minutes(inp, rows), tau)
    return r.set_index(["approach_id", "bin"])["y_hat"]


def map_estimates_b(d, bins) -> pd.Series:
    """The final Task B model (its saved per-fold, per-seed weights, seed-averaged) for every
    target approach, and 6808-NS, at `bins`, each predicted in the fold that holds out its site.
    For the map only; never scored."""
    import torch
    from src.data.features import build_features
    from src.models import registry
    name, run = final_runs()["B"]
    if "@" not in name:
        raise ValueError(f"map estimates need a learned final Task B model, not {name}")
    src_run = find_run(f"model_B_{name.replace('_ens@', '@')}")      # the seed ensemble's weights live here
    cfg = json.loads((src_run / "config.json").read_text())
    cls = registry.get(cfg["model"], "B")
    out = []
    for f in S.load_folds():
        aids = list(f.scored) + ([S.NEW_CAMERA] if int(S.NEW_CAMERA.split("-")[0]) in f.sites else [])
        inp = S.model_inputs(d, "B", fold=f.fold)
        F = build_features(inp, "train")
        rows = _map_rows(aids, bins)
        ps = []
        for s in cfg.get("train_seeds") or [0]:
            m = cls(seed=s, **cfg["hyperparameters"]).prepare(inp, F, "train")
            ck = torch.load(src_run / "weights" / f"fold{f.fold}_seed{s}.pt", weights_only=False)
            m.net.load_state_dict(ck["state"])
            ps.append(m.predict(inp, F, rows, fold=f.fold)["y_hat"].to_numpy())
        out.append(rows.assign(y_hat=np.mean(ps, axis=0)))
    return pd.concat(out).set_index(["approach_id", "bin"])["y_hat"]


def count_map_values(d, day=None) -> tuple[pd.Timestamp, dict]:
    """{(time, view): DataFrame(approach_id, value, kind)} for one test weekday at MAP_TIMES.
    Task A view: every target approach, its observed count where visible (observed and not hidden
    by test mask seed 0), else route_A's estimate; other approaches where observed. Task B view:
    every target approach (and 6808-NS) estimated by the final Task B model with its site held out.
    The estimates are made for every bin needed (map only, not scored)."""
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "test")]
    targets = S.load_targets()
    m = S.load_gap_masks("test", 0)
    if day is None:   # the test weekday with the most target approaches observed at both times
        cc = c[c["approach_id"].isin(targets) & (c["bin"].dt.strftime("%H:%M").isin(MAP_TIMES))]
        cc = cc.assign(day=cc["bin"].dt.normalize())
        cc = cc[cc["day"].dt.dayofweek < 6]
        day = cc.groupby("day").apply(lambda g: (g.groupby("approach_id")["observed"].sum() == 2).sum()).idxmax()
    bins = [day + pd.Timedelta(hours=int(t[:2]), minutes=int(t[3:])) for t in MAP_TIMES]
    A, B = map_estimates_a(d, bins), map_estimates_b(d, bins)
    hidden = set(zip(m["approach_id"], m["bin"]))
    out = {}
    for t, b in zip(MAP_TIMES, bins):
        cb = c[c["bin"] == b].set_index("approach_id")
        rows_a = []
        for aid, r in cb.iterrows():
            visible = bool(r["observed"]) and (aid, b) not in hidden
            if visible:
                rows_a.append({"approach_id": aid, "value": r["count"], "kind": "observed"})
            elif aid in targets:
                rows_a.append({"approach_id": aid, "value": A.get((aid, b), np.nan), "kind": "estimated (Task A)",
                               "hidden_by_mask": (aid, b) in hidden})
        rows_b = [{"approach_id": aid, "value": v, "kind": "estimated (Task B)",
                   "truth": cb["count"].get(aid, np.nan) if bool(cb["observed"].get(aid, False)) else np.nan}
                  for (aid, bb), v in B.items() if bb == b]
        out[(t, "A")] = pd.DataFrame(rows_a)
        out[(t, "B")] = pd.DataFrame(rows_b)
    return day, out


def count_maps(d) -> dict:
    day, vals = count_map_values(d)
    nodes, bounds = _map_ctx(d)
    vmax = float(np.nanpercentile(pd.concat(vals.values())["value"], 98))
    norm = Normalize(0, vmax)
    asp = (bounds[3] - bounds[1]) / (bounds[2] - bounds[0])
    with report_style():
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, WIDTH * 0.5 * asp * 2 * 0.86 + 0.8), layout="constrained")
        for i, t in enumerate(MAP_TIMES):
            for j, view in enumerate(["A", "B"]):
                ax = axes[i, j]
                _draw_map(ax, d, nodes, bounds)
                v = vals[(t, view)].dropna(subset=["value"])
                nn = nodes.loc[v["approach_id"]]
                other = nodes[~nodes.index.isin(v["approach_id"])]
                ax.scatter(other["x"], other["y"], s=5, color="#d9d9d9", edgecolor="none", zorder=4)
                for kind, mk in (("observed", "o"), ("estimated (Task A)", "D"), ("estimated (Task B)", "D")):
                    k = (v["kind"] == kind).to_numpy()
                    if k.any():
                        sc = ax.scatter(nn["x"][k], nn["y"][k], c=v["value"][k], cmap=SEQ, norm=norm, s=13 if mk == "o" else 11,
                                        marker=mk, edgecolor=INK, lw=0.35, zorder=6)
                ax.set_title(f"{t}, {'Task A view' if view == 'A' else 'Task B view'}", fontsize=MIN_PT, loc="left")
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=axes, location="bottom", shrink=0.8, aspect=30)
        cb.set_label(f"count per 15 min, {day:%a %d %b %Y}")
        handles = [Line2D([], [], marker="o", ls="", color=INK2, mfc="#86b6ef", ms=4, mew=0.4),
                   Line2D([], [], marker="D", ls="", color=INK2, mfc="#86b6ef", ms=3.6, mew=0.4),
                   Line2D([], [], marker="o", ls="", color="#d9d9d9", ms=3)]
        fig.legend(handles, ["observed", "estimated", "no value"], loc="outside upper center", ncol=3, frameon=False,
                   handletextpad=0.2, columnspacing=0.8)
        r = _save(fig, "count_maps")
    r["day"] = str(day.date())
    r["n"] = {f"{t} {v}": int(vals[(t, v)]["value"].notna().sum()) for t, v in vals}
    return r


def error_maps(d) -> dict:
    fin = final_runs()
    vals = {}
    a = run_breakdown(fin["A"][1], "approach_id", "A").set_index("level")["WAPE"]
    vals[f"Task A: {nice(fin['A'][0])}"] = a
    b = run_breakdown(fin["B"][1], "approach_id", "B", "held_out_site").set_index("level")["WAPE"]
    vals[f"Task B: {nice(fin['B'][0])} (per approach WAPE = WAPE_norm)"] = b
    c = run_breakdown(fin["C"][1], "approach_id", "C").set_index("level")["WAPE"]
    vals[f"Task C: {nice(fin['C'][0])}, pooled horizons"] = c
    nodes, bounds = _map_ctx(d)
    asp = (bounds[3] - bounds[1]) / (bounds[2] - bounds[0])
    with report_style():
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, WIDTH / 3 * asp * 0.95 + 0.75), layout="constrained")
        for ax, (title, v) in zip(axes, vals.items()):
            _draw_map(ax, d, nodes, bounds)
            norm = Normalize(0, float(np.ceil(v.max() * 10) / 10))
            other = nodes[~nodes.index.isin(v.index)]
            ax.scatter(other["x"], other["y"], s=4, color="#d9d9d9", edgecolor="none", zorder=4)
            n = nodes.loc[v.index]
            sc = ax.scatter(n["x"], n["y"], c=v.to_numpy(), cmap=SEQ, norm=norm, s=11, edgecolor=INK, lw=0.35, zorder=6)
            ax.set_title(title.split(":")[0], fontsize=MIN_PT, loc="left")
            cb = fig.colorbar(sc, ax=ax, location="bottom", shrink=0.9, aspect=12, pad=0.01)
            cb.ax.tick_params(labelsize=MIN_PT)
            cb.set_label("WAPE", fontsize=MIN_PT)
        r = _save(fig, "error_maps")
    r["values"] = {k: v.round(3).to_dict() for k, v in vals.items()}
    return r


FIGS = {"ingredients": ingredients, "spatial_forest": spatial_forest, "gap_length": gap_length, "horizon": horizon,
        "count_maps": count_maps, "error_maps": error_maps}


# ------------------------------------------------------------------ chunk 10
LC_STYLE = {"A": [("route", "route_A (final)", C[2], True), ("grin_none_corr@wape", "GRIN correction", C[0], True),
                  ("hybrid_interp_lowrank", "hybrid", C[1], False), ("day_scaled_ha", "day-scaled HA", C[3], False)],
            "C": [("tcn_corr@wape", "TCN correction (final)", C[2], True), ("tcn@wape", "TCN (WAPE)", C[0], True),
                  ("ridge_ar_l1", "ridge AR (abs. error)", C[1], False), ("ha_decay", "HA + residual", C[3], False)]}


def learning_curve_fig() -> dict:
    """Test WAPE against training days (Tasks C and A), seed bands (min-max over 3 seeds)."""
    with report_style():
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.3), layout="constrained")
        for ax, (task, title) in zip(axes, [("C", "Task C, forecasting"), ("A", "Task A, gap filling")]):
            T = pd.read_csv(TAB / f"learning_curve_task{task}.csv")
            for name, lab_, col, learned in LC_STYLE[task]:
                g = T[T["model"] == name].sort_values("n_days")
                if g.empty:
                    continue
                ax.plot(g["n_days"], g["test_WAPE"], marker="o" if learned else "s", ms=3.5, lw=1.4 if learned else 1.0,
                        color=col, ls="-" if learned else "--", label=lab_, mec=WHITE, mew=0.5)
                if g["n_seeds"].max() > 1:
                    ax.fill_between(g["n_days"], g["seed_min"], g["seed_max"], color=col, alpha=0.18, lw=0)
            lo_, hi_ = T["seed_min"].fillna(T["test_WAPE"]).min(), T["seed_max"].fillna(T["test_WAPE"]).max()
            ax.set_ylim(lo_ - 0.55 * (hi_ - lo_), hi_ + 0.05 * (hi_ - lo_))     # room for the legend below
            ax.set_xticks([14, 21, 28, 35])
            ax.set_title(title, loc="left")
            ax.set_ylabel("test WAPE")
            ax.legend(frameon=False, ncol=2, loc="lower left", handlelength=1.6, columnspacing=0.8)
        axes[-1].set_xlabel("training days (the last n days before 11 Oct)")
        return _save(fig, "learning_curve")


def intervals_fig() -> dict:
    """Coverage of the 80-percent intervals: by horizon (C) and gap length (A), before and after
    the split-conformal calibration on val1; by held-out approach (B, not calibrated)."""
    B = pd.read_csv(TAB / "intervals_breakdown.csv")
    if "calibration" not in B:
        B["calibration"] = "none"
    with report_style():
        fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.9), layout="constrained",
                                 gridspec_kw={"height_ratios": [1, 1, 1.5]})
        for ax, task, title in zip(axes, ["C", "A", "B"], ["Task C, TCN correction: by horizon",
                                                          "Task A, GRIN correction: by gap length",
                                                          "Task B, global profile x level interval: by approach"]):
            cals = ["none"] if task == "B" else ["none", "val1"]
            w = 0.6 / len(cals)
            for i, cal in enumerate(cals):
                g = B[(B["task"] == task) & (B["calibration"] == cal)]
                if task == "A":
                    g = g.set_index("level").reindex(GAP_ORDER).reset_index()
                x = np.arange(len(g)) + (i - (len(cals) - 1) / 2) * w
                ax.bar(x, g["coverage"], width=w, color=C[[0, 2][i]], edgecolor=WHITE,
                       label=None if task == "B" else ["quantile heads", "conformal (val1)"][i])
                if task != "B":
                    for xi, wd in zip(x, g["mean_width"]):
                        ax.text(xi, 0.06, f"{wd:.0f}", ha="center", fontsize=MIN_PT, color=WHITE, rotation=90,
                                va="bottom")
            ax.axhline(0.8, color=INK, lw=0.8, ls="--")
            ax.set_xticks(np.arange(len(g)), [str(v) for v in g["level"]], rotation=90 if task == "B" else 0)
            ax.set_ylim(0, 1)
            ax.set_ylabel("coverage")
            ax.set_title(title, loc="left")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h + [Line2D([], [], color=INK, ls="--", lw=0.8)], lab + ["target 0.80"],
                   loc="outside lower center", frameon=False, ncol=3)
        return _save(fig, "intervals")


def lead_lag_fig(n_pairs: int = 4) -> dict:
    """Cross-correlation of the de-profiled series vs lag for the strongest cross-site pairs, at 2
    and 15 minutes; the median travel time of each pair marked on the 2-minute panel."""
    P = pd.read_csv(TAB / "lead_lag_pairs.csv")
    Cc = pd.read_csv(TAB / "lead_lag_ccf.csv")
    top = P[~P["same_site"]].sort_values("peak_corr_2min", ascending=False).head(n_pairs)
    with report_style():
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.6), layout="constrained", sharex=True)
        for i, (_, r) in enumerate(top.iterrows()):
            col = C[[0, 1, 2, 6][i % 4]]
            lab_ = f"{r['from']} to {r['to']} (travel {r['median_travel_min']:.0f} min)"
            for ax, res in zip(axes, ["2 min", "15 min"]):
                g = Cc[(Cc["from"] == r["from"]) & (Cc["to"] == r["to"]) & (Cc["resolution"] == res)].sort_values("lag_min")
                ax.plot(g["lag_min"], g["corr"], color=col, lw=1.2, marker="o" if res == "15 min" else None, ms=3,
                        label=lab_ if res == "2 min" else None)
            axes[0].axvline(r["median_travel_min"], color=col, lw=0.7, ls=":")
        for ax, res in zip(axes, ["2-minute slots", "15-minute bins"]):
            ax.axvline(0, color=MUTED, lw=0.6)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_ylabel("correlation")
            ax.set_title(res, loc="left")
        axes[-1].set_xlabel("lag (min; > 0: downstream follows upstream)")
        fig.legend(loc="outside lower center", frameon=False, ncol=1, handlelength=1.4)
        return _save(fig, "lead_lag")


def external_forest_fig(A: pd.DataFrame) -> dict:
    """Spatial ablation on PEMS08 next to the pilot's Graph WaveNet rows, on ONE axis: the relative
    change of the pooled test WAPE, (with - without) / without, in percent, with its 95 % CI
    (the two datasets' WAPE levels differ about threefold, so absolute differences would not compare)."""
    A = A[A["group"] == "pooled"].copy()
    for c in ("diff", "ci_lo", "ci_hi"):
        A[c + "_rel"] = 100 * A[c] / A["WAPE_without"]
    order = [("PEMS08 (50 sensors)", "PEMS08, 50 loop detectors"), ("Lahore pilot (22 approaches)", "Lahore pilot, 22 approaches")]
    short = {"Graph WaveNet: distance graph vs no graph": "distance graph",
             "Graph WaveNet: distance graph + adaptive vs no graph": "distance graph + adaptive",
             "Graph WaveNet: edge-list graph vs no graph (sensitivity)": "edge-list graph (sensitivity)",
             "Graph WaveNet: distance graph + adaptive vs no graph, same capacity": "graph + adaptive, same capacity",
             "Graph WaveNet: graph vs no graph (movements graph)": "movements graph",
             "Graph WaveNet: graph + adaptive vs no graph (movements graph)": "movements graph + adaptive"}
    rows, ticks, labels, heads = [], [], [], set()
    y = 0
    for key, title in order:
        g = A[A["dataset"] == key]
        heads.add(y)
        ticks.append(y)
        labels.append(title)
        y += 1
        for _, r in g.iterrows():
            rows.append((y, r))
            ticks.append(y)
            labels.append(short.get(r["comparison"], r["comparison"]))
            y += 1
        y += 0.4
    with report_style():
        fig, ax = plt.subplots(figsize=(WIDTH, 0.21 * y + 0.95), layout="constrained")
        for yy, r in rows:
            col = HELPS if r["ci_hi"] < 0 else HURTS if r["ci_lo"] > 0 else NEUTRAL
            ax.plot([r["ci_lo_rel"], r["ci_hi_rel"]], [yy, yy], color=col, lw=1.2)
            ax.plot(r["diff_rel"], yy, marker="o", ms=4, color=col, mec=WHITE, mew=0.5)
        ax.axvline(0, color=INK, lw=0.7)
        ax.set_yticks(ticks, labels)
        for tl, yy in zip(ax.get_yticklabels(), ticks):
            if yy in heads:
                tl.set_fontweight("bold")
                tl.set_fontsize(FONT_HEAD)
        ax.set_ylim(y - 0.4, -0.8)
        ax.tick_params(axis="y", length=0, labelsize=MIN_PT)
        ax.set_xlabel("change in Task C test WAPE with the graph,\npercent (below 0: it helps; 95-percent CI)")
        handles = [Line2D([], [], color=c, marker="o", lw=1.2, ms=4) for c in (HELPS, HURTS, NEUTRAL)]
        fig.legend(handles, ["helps", "hurts", "not significant"], loc="outside lower center", ncol=3,
                   frameon=False, handlelength=1.2, columnspacing=0.8, handletextpad=0.3)
        return _save(fig, "external_forest")


def capture_rate_fig() -> dict:
    """Top: capture rate c_B per approach with a capture-recapture estimate (95 % day-bootstrap CI);
    the lane-coverage proxy where OSM tags the lanes. Bottom: pooled test WAPE of the final models and
    best baselines (Tasks A and C) on those approaches, uncorrected vs on capture-corrected counts."""
    E_ = pd.read_csv(TAB / "capture_estimates.csv")
    E_ = E_[E_["estimate"]].sort_values("c_hat")
    AC = pd.read_csv(TAB / "capture_corrected_AC.csv")
    AC = AC[AC["group"] == "pooled"]
    with report_style():
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 3.9), layout="constrained",
                                     gridspec_kw={"height_ratios": [1.2, 1]})
        y = np.arange(len(E_))
        ax.errorbar(E_["c_hat"], y, xerr=[E_["c_hat"] - E_["ci_lo"], E_["ci_hi"] - E_["c_hat"]], fmt="o", ms=4,
                    color=C[0], ecolor=C[0], elinewidth=1.2, capsize=0, label="capture-recapture")
        lp = E_["lane_proxy"]
        if lp.notna().any():
            ax.plot(lp, y, marker="D", ls="", ms=4, color=C[2], mec=WHITE, mew=0.5, label="lane proxy")
        ax.set_yticks(y, E_["approach_id"])
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("capture rate (share of passing vehicles read)")
        ax.legend(loc="lower left", frameon=False, handletextpad=0.3)
        labels, ticks = [], []
        for i, (task, g) in enumerate(AC.groupby("task")):
            un = g[g["counts"] == "uncorrected"].iloc[0]
            co = g[g["counts"] == "point"].iloc[0]
            for k, (lab, a, b) in enumerate([(un["a"], "WAPE_a", None), (un["b"], "WAPE_b", None)]):
                yy = i * 2.6 + k
                bx.plot([un[a], co[a]], [yy, yy], color=MUTED, lw=1)
                bx.plot(un[a], yy, "o", ms=4, color=C[0])
                bx.plot(co[a], yy, "s", ms=4, color=C[2])
                ticks.append(yy)
                labels.append(f"{task}: {lab.split(': ')[1]}")
        bx.set_yticks(ticks, labels)
        bx.set_ylim(max(ticks) + 0.8, -0.8)
        bx.set_xlabel("pooled test WAPE on the approaches with an estimate")
        fig.legend([Line2D([], [], color=C[0], marker="o", ls="", ms=4), Line2D([], [], color=C[2], marker="s", ls="", ms=4)],
                   ["WAPE on observed counts", "on capture-corrected counts"], loc="outside lower center", ncol=2,
                   frameon=False, handletextpad=0.3)
        return _save(fig, "capture_rate")
