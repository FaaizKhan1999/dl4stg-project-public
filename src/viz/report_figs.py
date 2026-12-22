"""Single-column (3.5 in wide) versions of the report figures, with text >= 7 pt.

Used by `--single-column` in scripts/viz_representations.py, viz_problem.py and
viz_baselines.py. Output: results/figures/report/<name>_1col.pdf (+ .png). The full-size
originals in results/figures/ are not touched.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import splits as S
from src.data.load import REPO_ROOT
from src.viz.eda import C, GRID, INK, INK2, MUTED
from src.viz.report_style import WHITE, report_style

SURFACE = WHITE  # report figures are on white

OUT = REPO_ROOT / "results" / "figures" / "report"
WIDTH = 3.5
MIN_PT = 7.0
# report roads on white (no tile basemap): (classes, colour, line width)
REPORT_ROADS = [(("residential", "unclassified"), "#ebebeb", 0.15),
                (("tertiary", "secondary"), "#d2d2d2", 0.35),
                (("primary", "trunk", "motorway"), "#b4b4b4", 0.8)]


def small():
    return report_style()


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    w = fig.get_size_inches()[0]
    assert abs(w - WIDTH) < 1e-6, f"{name}: width {w} in"
    fig.savefig(OUT / f"{name}_1col.pdf", facecolor="white", transparent=False)
    fig.savefig(OUT / f"{name}_1col.png", dpi=300, facecolor="white", transparent=False)
    sizes = [t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    plt.close(fig)
    return {"file": f"{name}_1col.pdf", "width_in": WIDTH, "min_font_pt": min(sizes)}


def white_map(ax, data, bounds, scale=1.0):
    """Road network from road_segments.parquet on white, instead of a tile basemap: thin light-grey
    lines, thicker for primary/trunk/motorway (links drawn thinner)."""
    from src.viz import maps as Mp
    classes = [c for cs, _, _ in REPORT_ROADS for c in cs]
    roads = Mp.roads_merc(data, bounds, classes=tuple(classes) + tuple(f"{c}_link" for c in classes))
    base = roads["highway"].str.replace("_link", "", regex=False)
    for z, (cs, col, lw) in enumerate(REPORT_ROADS):
        g = roads[base.isin(cs)]
        link = g["highway"].str.endswith("_link")
        for sub, w in ((g[~link], lw), (g[link], 0.6 * lw)):
            if len(sub):
                sub.plot(ax=ax, color=col, linewidth=w * scale, zorder=0.5 + 0.1 * z)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_aspect("equal")


# ------------------------------------------------------------------ Fig. 1
def overlay(cx, zoom_site: int = 3729, inset_rect=(0.47, 0.02, 0.52, 0.42), legend_loc="upper left",
            label_dx: dict | None = None, height: float = 4.3):
    """label_dx: per-site x offset of the id label in metres (default -250, left of the node;
    a positive offset puts the label right of the node, left-aligned)."""
    from src.grid.build import CHANNELS
    from src.viz import maps as Mp
    from src.viz.representations import SEQ, _cell_patches
    with small():
        fig, ax = plt.subplots(figsize=(WIDTH, height), layout="constrained")
        white_map(ax, cx.d, cx.bounds)
        _cell_patches(ax, cx.cells, lw=0.3, z=2)
        Mp.draw_edges(ax, cx.G, cx.nodes, color=INK, alpha=0.35, wscale=3.5)
        Mp.draw_nodes(ax, cx.nodes, size=14, arrows=False)
        for sid, g in cx.nodes.groupby("site_id"):
            r = g.iloc[0]
            dx = (label_dx or {}).get(sid, -250)
            ax.text(r["sx"] + dx, r["sy"], str(sid), fontsize=MIN_PT, ha="right" if dx < 0 else "left", va="center",
                    zorder=12,
                    bbox=dict(boxstyle="round,pad=0.1", fc=SURFACE, ec="none", alpha=0.85))
        n = cx.nodes[cx.nodes["site_id"] == zoom_site]
        sx, sy = n["sx"].iloc[0], n["sy"].iloc[0]
        half = 330
        ib = (sx - half, sy - half, sx + half, sy + half)
        ins = ax.inset_axes(list(inset_rect))
        white_map(ins, cx.d, ib, scale=2.5)
        cell = cx.cells[cx.cells["approaches"].apply(lambda v: any(x.startswith(str(zoom_site)) for x in v))]
        cell.plot(ax=ins, color=SEQ[3], alpha=0.25, edgecolor=INK, linewidth=1.2, zorder=3)
        Mp.draw_nodes(ins, n, size=28, arrow_len=80)
        for aid, r in n.iterrows():
            h = np.radians(r["heading_deg"])
            ins.text(r["x"] + 150 * np.sin(h), r["y"] + 135 * np.cos(h), CHANNELS[cx.grid.index[aid][2]],
                     fontsize=MIN_PT, ha="center", va="center", fontweight="bold", zorder=12)
        ins.set_xlim(ib[0], ib[2])
        ins.set_ylim(ib[1], ib[3])
        ins.text(0.97, 0.03, f"{zoom_site}: 1 cell,\n4 nodes", transform=ins.transAxes, va="bottom",
                 ha="right", fontsize=MIN_PT, zorder=20,
                 bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))
        for s_ in ins.spines.values():
            s_.set_edgecolor(INK)
        ax.indicate_inset_zoom(ins, edgecolor=INK, alpha=0.7)
        for a in (ax, ins):
            a.set_xlabel("")
            a.set_ylabel("")
        h = Mp.legend_handles([("target approach", Mp.CATEGORY_COLOR["target"], "node"),
                               ("input only / new camera", Mp.CATEGORY_COLOR["input only"], "node"),
                               ("movement edge", INK, 1.5)])
        h.append(plt.Rectangle((0, 0), 1, 1, fc=SEQ[2], ec=INK, alpha=0.75, label="occupied 500 m cell"))
        ax.legend(handles=h, loc=legend_loc, frameon=True, facecolor=SURFACE, framealpha=0.9,
                  handlelength=1.2, borderpad=0.3, labelspacing=0.25)
        return _save(fig, "c_grid_vs_graph_overlay")


# ------------------------------------------------------------------ Fig. 2
def task_b_level(d):
    from src.viz.baseline_figs import breakdowns, preds
    p = preds("B", "global_profile")
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "test") & S.scorable(c, S.load_targets())]
    br = breakdowns("B", "global_profile")
    br = br[(br["variant"] == "main") & (br["group"] == "pooled") & (br["by"] == "approach_id")]
    os_ = br.set_index("level")["WAPE_oracle_scale"]
    rows = []
    for f in S.load_folds():
        for aid in f.scored:
            t = c[c["approach_id"] == aid]
            q = p[(p["fold"] == f.fold) & (p["approach_id"] == aid)].set_index("bin")["y_hat"]
            rows.append({"a": aid, "x": t["count"].median(), "y": q.reindex(t["bin"]).median(),
                         "w": os_.get(aid, np.nan)})
    r = pd.DataFrame(rows)
    with small():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
        lim = max(r["x"].max(), r["y"].max()) * 1.08
        ax.plot([0, lim], [0, lim], color=MUTED, lw=0.9, ls="--")
        ax.text(lim * 0.97, lim * 0.9, "1:1", fontsize=MIN_PT, color=INK2, ha="right")
        r = r.dropna(subset=["x", "y"])  # an approach without predictions has nothing to plot
        sc = ax.scatter(r["x"], r["y"], s=12 + 120 * r["w"].fillna(0), color=C[0], alpha=0.75,
                        edgecolor=SURFACE, lw=0.6)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        from adjustText import adjust_text
        texts = [ax.text(x, y, a, fontsize=MIN_PT, zorder=5) for x, y, a in zip(r["x"], r["y"], r["a"])]
        # keep labels off the markers: static points on each marker's outline (radius from size)
        fig.canvas.draw()
        px = ax.transData.transform(np.c_[r["x"], r["y"]])
        rad = np.sqrt(sc.get_sizes()) / 2 * fig.dpi / 72 + 1
        ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ring = np.concatenate([px] + [px + np.c_[rad * np.cos(t), rad * np.sin(t)] for t in ang])
        rx, ry = ax.transData.inverted().transform(ring).T
        adjust_text(texts, x=rx, y=ry, target_x=r["x"].to_numpy(), target_y=r["y"].to_numpy(), ax=ax,
                    expand=(1.05, 1.2), force_text=(0.1, 0.2), force_static=(0.05, 0.1), force_pull=(0.05, 0.05),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
        ax.set_xlabel("true median count (test)")
        ax.set_ylabel("predicted level (global profile)")
        for w in (0.2, 0.4):
            ax.scatter([], [], s=12 + 120 * w, color=C[0], alpha=0.75, label=f"oracle-scale WAPE {w}")
        ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
        return _save(fig, "task_b_level_vs_shape")


# ------------------------------------------------------------------ Fig. 2 alternative
def gap_examples(d):
    from src.viz.baseline_figs import COL, lab, preds
    truth = d["counts_15min"].set_index(["approach_id", "bin"])
    m = S.load_gap_masks("test", 0)
    from src.viz.baseline_figs import final_model
    names = ["linear_interp", "hist_avg", "day_scaled_ha", "hybrid_interp_lowrank"]
    f = final_model("A")
    if f:
        names.append(f)
        COL = {**COL, f: C[2]}
    P = {n: preds("A", n).query("seed == 0").set_index(["approach_id", "bin"])["y_hat"] for n in names}
    k = pd.MultiIndex.from_frame(m[["approach_id", "bin"]])
    m = m.assign(y=truth.loc[k, "count"].to_numpy(), ha=P["hist_avg"].reindex(k).to_numpy())
    blk = m.groupby("block_id").agg(aid=("approach_id", "first"), start=("bin", "min"), n=("bin", "size"),
                                    L=("block_len_min", "first"), long=("is_long", "first"), y=("y", "sum"))
    blk["err"] = m.assign(e=(m["ha"] - m["y"]).abs()).groupby("block_id")["e"].sum() / blk["y"].clip(lower=1)
    picks = []
    for is_long in (False, True):
        g = blk[(blk["long"] == is_long) & (blk["n"] >= (2 if not is_long else 5))].sort_values("err")
        picks.append(g.iloc[len(g) // 2])
    with small():
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.6), layout="constrained")
        for ax, r in zip(axes, picks):
            day = r["start"].normalize()
            bins = pd.date_range(day + pd.Timedelta(hours=6), periods=52, freq="15min")
            key = pd.MultiIndex.from_arrays([[r["aid"]] * 52, bins])
            t = truth.reindex(key)
            x = bins.hour + bins.minute / 60
            hid = set(m.loc[m["block_id"] == r.name, "bin"])
            hm = np.array([b in hid for b in bins])
            y = np.where(t["observed"].fillna(False).to_numpy(bool), t["count"].to_numpy(float), np.nan)
            ax.plot(x, np.where(~hm, y, np.nan), color=INK, lw=1.2, label="visible")
            near = hm | np.r_[hm[1:], False] | np.r_[False, hm[:-1]]
            ax.plot(x, np.where(near, y, np.nan), color=INK, lw=1.0, ls="--", label="hidden truth")
            t0 = r["start"].hour + r["start"].minute / 60
            ax.axvspan(t0, t0 + r["L"] / 60, color=GRID, lw=0, zorder=0)
            for n in names:
                ax.plot(x, np.where(hm, P[n].reindex(key).to_numpy(), np.nan), color=COL[n], lw=1.2,
                        marker="o", ms=2, label={"hybrid_interp_lowrank": "hybrid", "day_scaled_ha": "day-scaled HA",
                                                 "linear_interp": "linear interp.", "route": "route_A (final)"}.get(n, lab(n)))
            ax.set_xlim(6, 19)
            ax.set_xticks(range(6, 20, 3), [f"{h:02d}:00" for h in range(6, 20, 3)])
            ax.set_ylim(bottom=0)
            ax.set_title(f"{'long' if r['long'] else 'short'} gap ({int(r['L'])} min), {r['aid']}", loc="left")
            ax.set_ylabel("count / 15 min")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False,
                   handlelength=1.4, columnspacing=0.8, handletextpad=0.4, labelspacing=0.2)
        return _save(fig, "gap_examples")


# ------------------------------------------------------------------ Fig. 3 options
def dusk(d):
    from src.viz.problem import NIGHT_COLOR, _counts, _sunset
    c = _counts(d)
    a = d["approaches"].set_index("approach_id")
    o = c[c["observed"] & c["approach_id"].isin(a.index[a["lane_cameras"] > 0])]
    last = o.groupby(["approach_id", "date"])["tod"].max().reset_index()
    last["tod"] += 0.25
    last["nc"] = last["approach_id"].map(a["night_class"])
    sun = _sunset(sorted(c["date"].unique()))
    rng = np.random.default_rng(0)
    with small():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.5), layout="constrained")
        for nc, g in last[last["nc"] != "unknown"].groupby("nc"):
            ax.scatter(g["date"] + pd.to_timedelta(rng.uniform(-0.3, 0.3, len(g)), unit="D"), g["tod"], s=3,
                       color=NIGHT_COLOR.get(nc, MUTED), alpha=0.6, lw=0, label=nc.replace("_", "-"))
        ax.plot(sun.index, sun["sunset_h"], color=INK, lw=1.4, label="sunset")
        ax.set_ylim(15.5, 19.1)
        ax.set_yticks(range(16, 20), [f"{h}:00" for h in range(16, 20)])
        ax.xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(bymonthday=[1, 15]))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%-d %b"))
        ax.set_ylabel("end of last observed bin")
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False,
                   markerscale=3, handlelength=1.2, columnspacing=0.7, handletextpad=0.3)
        return _save(fig, "dusk")


def outages_matrix(d):
    import itertools
    from src.viz.problem import SEQ_CMAP
    c = d["counts_15min"]
    e = c[c["approach_id"].isin(S.target_approaches(d))].copy()
    e["site"] = e["approach_id"].str[:4]
    e["down"] = e["reason"].isin(["site_down", "lanes_down"])
    D = e.groupby(["bin", "site"])["down"].all().unstack("site")
    sites = sorted(D.columns)
    P = np.array([[(D[A_] & D[B_]).sum() / max(D[A_].sum(), 1) for B_ in sites] for A_ in sites])
    with small():
        fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
        im = ax.imshow(P, cmap=SEQ_CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(sites)), sites, rotation=45)
        ax.set_yticks(range(len(sites)), sites)
        for i, j in itertools.product(range(len(sites)), repeat=2):
            if i != j:
                ax.text(j, i, f"{P[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=MIN_PT,
                        color=SURFACE if P[i, j] > 0.55 else INK)
        ax.set_xlabel("site B")
        ax.set_ylabel("site A (down)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85, label="P(B down | A down)")
        return _save(fig, "outages_together_matrix")


# ------------------------------------------------------------------ missingness
# `reason` merged into four classes; observed includes `quiet` (README: ok/quiet are observed).
MISS_CLASSES = {
    "observed": ("ok", "quiet"),
    "outage": ("site_down", "lanes_down", "lanes_partial", "approach_partial"),
    "dark": ("dark_blind", "dark_partial"),
    "not in service": ("not_in_service", "not_instrumented"),
}
# Pale background for observed; all pairs pass the CVD check (worst all-pairs deutan dE 15.4).
MISS_COLORS = ["#cfe1f2", "#D55E00", "#1d1d35", "#a3a3a3"]


def missingness(d):
    """Bin status of every approach over all 60 days (3,120 bins in a row), aggregate data only."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    c = d["counts_15min"]
    cls = {r: i for i, rs in enumerate(MISS_CLASSES.values()) for r in rs}
    unknown = set(c["reason"].unique()) - set(cls)
    assert not unknown, f"unmapped reasons: {unknown}"
    bins = np.sort(c["bin"].unique())
    ids = sorted(c["approach_id"].unique())                 # sorted id = grouped by site
    bi = pd.Series(np.arange(len(bins)), index=bins)
    ai = {a: i for i, a in enumerate(ids)}
    img = np.full((len(ids), len(bins)), np.nan)
    img[c["approach_id"].map(ai).to_numpy(), bi[c["bin"]].to_numpy()] = c["reason"].map(cls).to_numpy()
    assert not np.isnan(img).any()
    targets = set(S.target_approaches(d))
    days = pd.DatetimeIndex(bins).normalize().unique()
    per_day = len(bins) // len(days)
    cmap = ListedColormap(MISS_COLORS)
    with small():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
        ax.imshow(img, aspect="auto", interpolation="none", cmap=cmap,
                  norm=BoundaryNorm(np.arange(-0.5, len(MISS_COLORS)), cmap.N))
        ax.grid(False)
        # sites: thin separators, one label per site
        site = [a[:4] for a in ids]
        starts = [i for i in range(len(ids)) if i == 0 or site[i] != site[i - 1]]
        for i in starts[1:]:
            ax.axhline(i - 0.5, color=SURFACE, lw=0.8)
        ends = starts[1:] + [len(ids)]
        ax.set_yticks([(s + e - 1) / 2 for s, e in zip(starts, ends)], [site[s] for s in starts])
        ax.tick_params(axis="y", length=0)
        ax.set_ylabel("site (one row per approach)")
        # target approaches: a marker just right of the plot
        for a in targets:
            ax.plot(1.012, 1 - (ai[a] + 0.5) / len(ids), marker="<", ms=2.6, color=INK, mew=0,
                    transform=ax.transAxes, clip_on=False)
        # days: tick every 7 days; train / val / test boundaries
        wk = range(0, len(days), 7)
        ax.set_xticks([i * per_day - 0.5 for i in wk], [f"{days[i].day} {days[i]:%b}" if j == 0 or days[i].month != days[i - 7].month
                                                    else str(days[i].day) for j, i in enumerate(wk)])
        ax.set_xlabel("day (06:00\u201319:00 each, 15-min bins)")
        p = S.periods()
        for k in ("val", "test"):
            x = bi.index.searchsorted(p[k][0]) - 0.5
            ax.axvline(x, color=INK, lw=0.6)
        edges = [0, bi.index.searchsorted(p["val"][0]), bi.index.searchsorted(p["test"][0]), len(bins)]
        for (x0, x1), name in zip(zip(edges[:-1], edges[1:]), ("train", "val", "test")):
            ax.text((x0 + x1) / 2, -0.8, name, ha="center", va="bottom", fontsize=MIN_PT, color=INK)
        handles = [Patch(facecolor=col, edgecolor=INK2, lw=0.3, label=k)
                   for k, col in zip(MISS_CLASSES, MISS_COLORS)]
        handles.append(plt.Line2D([], [], marker="<", ls="", ms=3.5, color=INK, label="target"))
        fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False,
                   handlelength=1.0, handletextpad=0.4, columnspacing=0.9)
        return _save(fig, "missingness")


REPRESENTATIONS = {"overlay": overlay}
PROBLEM = {"dusk": dusk, "outages_matrix": outages_matrix, "missingness": missingness}
BASELINES = {"task_b_level": task_b_level, "gap_examples": gap_examples}
