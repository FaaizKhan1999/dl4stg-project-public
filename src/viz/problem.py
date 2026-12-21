"""Figures that explain the problem (Part 3): corridor-day GIFs, space-time diagrams, dusk,
outages that happen together, vehicle mix. Entry point: scripts/viz_problem.py.

Aggregated counts only (15-min bins per approach); no plates or per-vehicle data.
"""
from __future__ import annotations

import io
import itertools
from pathlib import Path

import geopandas as gpd
import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from shapely import wkt
from shapely.geometry import Point
from shapely.ops import linemerge, unary_union

from src import splits as S
from src.data.features import sun_times
from src.viz import maps as Mp
from src.viz.eda import C, GRID, INK, INK2, MUTED, SURFACE, _tod_axis

BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUES)
NIGHT_COLOR = {"night_ok": C[0], "night_partial": C[3], "night_blind": C[1], "unknown": MUTED}


def _counts(d):
    c = d["counts_15min"].copy()
    c["date"] = c["bin"].dt.tz_localize(None).dt.normalize()
    c["slot"] = ((c["bin"].dt.hour - 6) * 4 + c["bin"].dt.minute // 15).astype(int)
    c["tod"] = c["bin"].dt.hour + c["bin"].dt.minute / 60
    c["dow"] = c["bin"].dt.day_of_week
    return c


def _train_median(d):
    c = d["counts_15min"]
    c = c[S.in_period(c["bin"], "train") & c["observed"]]
    return c.groupby("approach_id")["count"].median()


def _sunset(dates):
    st = sun_times(sorted(pd.to_datetime(dates).date))
    st["sunset_h"] = st["sunset"].dt.hour + st["sunset"].dt.minute / 60
    st["sunrise_h"] = st["sunrise"].dt.hour + st["sunrise"].dt.minute / 60
    return st.set_index("date")


# ------------------------------------------------------------------ 1. corridor day GIF
def _pick_days(d):
    c = _counts(d)
    targets = S.target_approaches(d)
    tr = c[S.in_period(c["bin"], "train") & c["approach_id"].isin(targets)]
    share = tr.groupby("date")["observed"].mean()
    dow = pd.Series(pd.to_datetime(share.index).dayofweek, index=share.index)
    weekday = share[dow.between(1, 3)].idxmax()  # Tue-Thu, most complete
    sunday = share[dow == 6].idxmax()
    return pd.Timestamp(weekday), pd.Timestamp(sunday)


def approach_arms(d, reach_m: float = 400, max_turn: float = 45) -> gpd.GeoDataFrame:
    """Per approach, the OSM segments of its way within `reach_m` of the site whose bearing is
    within `max_turn` degrees of the attached segment's bearing (the approach's road arm)."""
    rs = d["road_segments"]
    g = gpd.GeoDataFrame(rs, geometry=rs["geometry_wkt"].map(wkt.loads), crs=4326).to_crs("EPSG:32643")
    g = g.set_index("seg_id")
    a = d["approaches"]
    sites = gpd.GeoSeries(gpd.points_from_xy(a["lon"], a["lat"]), crs=4326).to_crs("EPSG:32643")
    geoms = []
    for (_, r), p in zip(a.iterrows(), sites):
        s0 = g.loc[r["osm_segment_id"]]
        c = g[(g["way_id"] == s0["way_id"])]
        db = np.abs((c["bearing_deg"].astype(float) - float(s0["bearing_deg"]) + 180) % 360 - 180)
        c = c[(db <= max_turn) & (c.geometry.distance(p) <= reach_m)]
        geoms.append(unary_union(list(c.geometry) + [s0.geometry]))
    return gpd.GeoDataFrame({"approach_id": a["approach_id"].to_numpy()}, geometry=geoms,
                            crs="EPSG:32643").to_crs(Mp.MERC)


def corridor_day(d, out: Path, max_mb: float = 15.0):
    """One GIF per day: attached road segments coloured by normalised count, nodes sized by count,
    grey = missing, black = dark (sun down) and missing. 4 frames per hour, 0.75 s per frame."""
    c = _counts(d)
    med = _train_median(d)
    nodes = Mp.nodes_merc(d)
    bounds = Mp.corridor_bounds(d, pad_m=700)
    roads = Mp.roads_merc(d, bounds)
    att = approach_arms(d)
    norm = BoundaryNorm([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 10], len(BLUES) + 1, extend="neither")
    cmap = ListedColormap(["#eef4fc"] + BLUES)
    results = {}
    for label, day in zip(("weekday", "sunday"), _pick_days(d)):
        g = c[c["date"] == day].set_index(["approach_id", "slot"]).sort_index()
        sun = _sunset([day]).iloc[0]
        frames = []
        fig, ax = plt.subplots(figsize=(6.2, 7.4), dpi=110)
        Mp.basemap(ax, bounds, alpha=0.5)
        Mp.draw_roads(ax, roads, color="#8b8a86", alpha=0.6)
        segs, seg_owner = [], []
        for i, geom in enumerate(att.geometry):
            for part in getattr(geom, "geoms", [geom]):
                segs.append(np.asarray(part.coords))
                seg_owner.append(i)
        seg_owner = np.array(seg_owner)
        lc = LineCollection(segs, linewidths=6, capstyle="round", zorder=5)
        ax.add_collection(lc)
        sc = ax.scatter(nodes.loc[att["approach_id"], "x"], nodes.loc[att["approach_id"], "y"],
                        s=20, zorder=8, edgecolor=SURFACE, linewidths=1)
        clock = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=16,
                        fontweight="bold", color=INK, zorder=20,
                        bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=INK2, alpha=0.95))
        sub = ax.text(0.03, 0.885, "", transform=ax.transAxes, va="top", fontsize=8.5, color=INK2, zorder=20,
                      bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9))
        ax.set_title(f"Multan Road corridor, {day:%a %d %b %Y}: counts per 15 min", fontsize=10)
        # legend
        handles = [plt.Line2D([], [], color=cmap(norm(v)), lw=6, label=lab) for v, lab in
                   [(0.1, "< 0.25 × median"), (0.6, "≈ 0.5–0.75"), (1.1, "≈ 1–1.25"), (2.5, "> 2 × median")]]
        handles += [plt.Line2D([], [], marker="o", ls="", color=MUTED, label="missing"),
                    plt.Line2D([], [], marker="o", ls="", color=INK, label="missing, sun down")]
        ax.legend(handles=handles, loc="lower right", fontsize=7, frameon=True, facecolor=SURFACE,
                  title="count ÷ approach median", title_fontsize=7)
        ids = att["approach_id"].tolist()
        for slot in range(52):
            t = day + pd.Timedelta(hours=6, minutes=15 * slot)
            obs = np.array([bool(g.loc[(a, slot), "observed"]) if (a, slot) in g.index else False for a in ids])
            cnt = np.array([g.loc[(a, slot), "count"] if (a, slot) in g.index else np.nan for a in ids], float)
            dark = np.array([bool(g.loc[(a, slot), "dark"]) if (a, slot) in g.index else False for a in ids])
            z = cnt / med.reindex(ids).to_numpy()
            seg_col = [cmap(norm(v)) if o and np.isfinite(v) else (0.6, 0.6, 0.58, 0.5) for v, o in zip(z, obs)]
            lc.set_color([seg_col[i] for i in seg_owner])
            node_col = [cmap(norm(v)) if o and np.isfinite(v) else (INK if dk else MUTED)
                        for v, o, dk in zip(z, obs, dark)]
            sizes = np.where(obs, 15 + 0.25 * np.nan_to_num(cnt), 30)
            sc.set_facecolor(node_col)
            sc.set_sizes(sizes)
            clock.set_text(f"{t:%H:%M}")
            after = t >= sun["sunset"].tz_localize(None) if sun["sunset"].tzinfo is None else \
                t.tz_localize("Asia/Karachi") >= sun["sunset"]
            sub.set_text(f"sunset {sun['sunset']:%H:%M}" + ("  ●  after sunset" if after else "") +
                         f"\n{int(obs.sum())}/{len(ids)} approaches observed")
            buf = io.BytesIO()
            ax.set_xlabel("")
            ax.set_ylabel("")
            fig.savefig(buf, format="png", dpi=110)
            buf.seek(0)
            frames.append(iio.imread(buf)[..., :3])
        plt.close(fig)
        path = out / f"corridor_day_{label}.gif"
        results[label] = _write_gif(frames, path, max_mb, duration_ms=750)
    return results


def _write_gif(frames, path, max_mb, duration_ms):
    """Write a GIF; if it is too large, halve resolution / drop every other frame."""
    from PIL import Image
    fr, dur = frames, duration_ms
    for attempt in range(4):
        imgs = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=128) for f in fr]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=dur, loop=0, optimize=True)
        mb = path.stat().st_size / 1e6
        if mb <= max_mb:
            return {"path": str(path.name), "MB": round(mb, 2), "frames": len(fr), "ms_per_frame": dur}
        if attempt % 2 == 0:
            fr = [np.asarray(Image.fromarray(f).resize((f.shape[1] * 3 // 4, f.shape[0] * 3 // 4))) for f in fr]
        else:
            fr, dur = fr[::2], dur * 2
    return {"path": str(path.name), "MB": round(mb, 2), "frames": len(fr), "warning": "over size limit"}


# ------------------------------------------------------------------ 2. space-time
def corridor_line(d):
    """Multan Road (+ its N5 continuation) as one line in UTM, from the OSM segments."""
    rs = d["road_segments"]
    names = {"Multan Road", "قومی شاہراہ"}
    seg = rs[rs["name"].isin(names) & rs["highway"].isin(["primary", "trunk"])]
    g = gpd.GeoSeries(seg["geometry_wkt"].map(wkt.loads), crs=4326).to_crs("EPSG:32643")
    merged = linemerge(unary_union(list(g)))
    parts = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
    return max(parts, key=lambda p: p.length)


def site_positions_along(d, max_off_m=400):
    a = d["approaches"].groupby("site_id")[["lat", "lon", "site_name"]].first()
    line = corridor_line(d)
    p = gpd.GeoSeries(gpd.points_from_xy(a["lon"], a["lat"]), index=a.index, crs=4326).to_crs("EPSG:32643")
    dist = p.apply(lambda q: line.project(q))
    off = p.apply(lambda q: line.distance(q))
    pos = pd.DataFrame({"along_m": dist, "offset_m": off, "name": a["site_name"]})
    pos = pos[pos["offset_m"] <= max_off_m]
    # orient so 0 = southernmost site
    south = a.loc[pos.index, "lat"].idxmin()
    if pos.loc[south, "along_m"] > pos["along_m"].median():
        pos["along_m"] = pos["along_m"].max() - pos["along_m"]
    pos["km"] = (pos["along_m"] - pos["along_m"].min()) / 1000
    return pos.sort_values("km")


def _direction(heading):
    h = np.asarray(heading, float) % 360
    return np.where((h >= 300) | (h < 120), "northbound (into the city)",
                    np.where((h >= 120) & (h < 300), "southbound (out of the city)", ""))


def space_time(d, out: Path):
    c = _counts(d)
    med = _train_median(d)
    a = d["approaches"].set_index("approach_id")
    pos = site_positions_along(d)
    corridor = {"Multan Road", "قومی شاہراہ"}  # Multan Road and its N5 continuation
    a = a[a["site_id"].isin(pos.index) & (a["lane_cameras"] > 0) & a["road_name"].isin(corridor)].copy()
    a["dir"] = _direction(a["heading_deg"])
    a["km"] = a["site_id"].map(pos["km"])
    tr = c[S.in_period(c["bin"], "train") & (c["dow"] < 5)]
    from src.graph.build import period_movements
    tt = d["travel_times_15min"]
    tt = tt[S.in_period(tt["bin"], "train") & (tt["bin"].dt.day_of_week < 5)]

    def panel(ax, Z, miss, appr, title):
        y = appr["km"].to_numpy()
        order = np.argsort(y)
        y, Z, miss, ids = y[order], Z[order], miss[order], appr.index.to_numpy()[order]
        mids = (y[1:] + y[:-1]) / 2
        edges = np.r_[y[0] - 0.4, mids, y[-1] + 0.4]
        x = 6 + np.arange(53) / 4
        mesh = ax.pcolormesh(x, edges, np.ma.masked_invalid(Z), cmap=SEQ_CMAP, vmin=0, vmax=2,
                             shading="flat")
        hm = np.ma.masked_where(~miss, np.ones_like(Z))
        ax.pcolor(x, edges, hm, hatch="////", alpha=0.0, shading="flat")
        for (i, j) in zip(*np.where(miss)):
            ax.add_patch(plt.Rectangle((x[j], edges[i]), 0.25, edges[i + 1] - edges[i], fill=True,
                                       fc=(1, 1, 1, 0.55), ec=MUTED, hatch="////", lw=0, zorder=3))
        for yy, aid in zip(y, ids):
            ax.text(18.95, yy, f" {aid}", va="center", fontsize=7, color=INK2)
        # travel-time trajectories in the direction of travel, every hour (median, training weekdays)
        seq = list(ids) if title.startswith("northbound") else list(ids)[::-1]
        for h in range(6, 18):
            t, ok = h + 0.0, True
            for u, v in zip(seq[:-1], seq[1:]):
                q = tt[(tt["from_approach"] == u) & (tt["to_approach"] == v)]
                q = q[(q["bin"].dt.hour + q["bin"].dt.minute / 60).between(t - 0.5, t + 0.5)]
                if len(q) < 3:
                    ok = False
                    break
                dt = float(np.median(np.repeat(q["median_s"], q["vehicles"]))) / 3600
                ax.plot([t, t + dt], [a.loc[u, "km"], a.loc[v, "km"]], color=C[1], lw=1.6, zorder=6)
                t += dt
        _tod_axis(ax)
        ax.set_ylabel("km along the corridor from the southernmost site")
        ax.set_title(title, fontsize=9.5)
        ax.grid(False)
        return mesh

    for version in ("weekday_mean", "example_day"):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
        for ax, (dname, appr) in zip(axes, a.groupby("dir")):
            if version == "weekday_mean":
                g = tr[tr["approach_id"].isin(appr.index)]
                Z = g[g["observed"]].groupby(["approach_id", "slot"])["count"].mean().unstack().reindex(
                    index=appr.index, columns=range(52))
                miss = (1 - g.groupby(["approach_id", "slot"])["observed"].mean().unstack().reindex(
                    index=appr.index, columns=range(52))) > 0.5
                title = f"{dname}: mean over training weekdays"
            else:
                day = _pick_days(d)[0]
                g = c[(c["date"] == day) & c["approach_id"].isin(appr.index)]
                Z = g.pivot(index="approach_id", columns="slot", values="count").reindex(
                    index=appr.index, columns=range(52))
                miss = ~g.pivot(index="approach_id", columns="slot", values="observed").reindex(
                    index=appr.index, columns=range(52)).fillna(False).astype(bool)
                title = f"{dname}: {day:%a %d %b %Y}"
            Zn = (Z.to_numpy(float) / med.reindex(appr.index).to_numpy()[:, None])
            Zn[~np.isfinite(Zn)] = np.nan
            mesh = panel(axes[list(a.groupby("dir").groups).index(dname)], Zn,
                         miss.to_numpy(bool), appr, title)
        fig.subplots_adjust(right=0.86, wspace=0.18)
        cax = fig.add_axes([0.905, 0.18, 0.012, 0.65])
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_label("count ÷ approach's training median")
        handles = [plt.Rectangle((0, 0), 1, 1, fc=(1, 1, 1, 0.55), ec=MUTED, hatch="////",
                                 label="missing in > 50% of days" if version == "weekday_mean" else "missing"),
                   plt.Line2D([], [], color=C[1], lw=1.6, label="median travel time between consecutive sites "
                                                                 "(departing on the hour)")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.45, -0.02))
        fig.suptitle("Space-time diagram of Multan Road + N5 (sites projected onto the OSM road line)",
                     fontweight="bold")
        fig.subplots_adjust(bottom=0.14)
        fig.savefig(out / f"space_time_{version}.png", bbox_inches=None)
        plt.close(fig)
    return {"sites_on_corridor": pos.index.tolist(), "km": pos["km"].round(2).tolist()}


# ------------------------------------------------------------------ 3. dusk
def dusk(d, out: Path):
    from astral import Observer
    from astral.sun import dusk as civil_dusk
    from zoneinfo import ZoneInfo
    from src.data.features import LAHORE
    c = _counts(d)
    a = d["approaches"].set_index("approach_id")
    o = c[c["observed"] & c["approach_id"].isin(a.index[a["lane_cameras"] > 0])]
    last = o.groupby(["approach_id", "date"])["tod"].max().reset_index()
    last["tod"] += 0.25  # end of the last observed bin
    last["night_class"] = last["approach_id"].map(a["night_class"])
    dates = sorted(c["date"].unique())
    sun = _sunset(dates)
    obs_, tz = Observer(latitude=LAHORE[0], longitude=LAHORE[1]), ZoneInfo("Asia/Karachi")
    cd = pd.Series([civil_dusk(obs_, pd.Timestamp(x).date(), tzinfo=tz) for x in dates], index=dates)
    cd_h = cd.apply(lambda t: t.hour + t.minute / 60)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    rng = np.random.default_rng(0)
    for nc, g in last.groupby("night_class"):
        ax.scatter(g["date"] + pd.to_timedelta(rng.uniform(-0.3, 0.3, len(g)), unit="D"), g["tod"],
                   s=10, color=NIGHT_COLOR.get(nc, MUTED), alpha=0.6, lw=0, label=nc)
    ax.plot(sun.index, sun["sunset_h"], color=INK, lw=2, label="sunset")
    ax.plot(cd_h.index, cd_h.values, color=INK, lw=1.2, ls="--", label="civil dusk")
    ax.set_ylim(14, 19.1)
    ax.set_ylabel("end of the last observed bin (h)")
    ax.set_title("Last observed bin per approach and day vs sunset (bins end at 19:00)")
    ax.legend(loc="lower left", fontsize=8, ncol=3, markerscale=2)
    ax = axes[1]
    st = sun["sunset"]
    c2 = c[c["approach_id"].isin(S.target_approaches(d))].copy()
    c2["to_sunset"] = (c2["date"].map(st) - c2["bin"]).dt.total_seconds() / 60
    c2["night_class"] = c2["approach_id"].map(a["night_class"])
    c2 = c2[c2["to_sunset"].between(-120, 180)]
    c2["b"] = (np.floor(c2["to_sunset"] / 15) * 15).astype(int)
    for nc, g in c2.groupby("night_class"):
        s = g.groupby("b")["observed"].mean()
        ax.plot(-s.index, s.values, color=NIGHT_COLOR.get(nc, MUTED), lw=2, label=nc)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("minutes relative to sunset (negative = before)")
    ax.set_ylabel("share of bins observed (target approaches)")
    ax.set_ylim(0, 1)
    ax.set_title("Observed share around sunset")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "dusk.png")
    plt.close(fig)
    blind = last[last["night_class"] == "night_blind"]
    gap = (blind["date"].map(sun["sunset_h"]) - blind["tod"]) * 60
    return {"night_blind_last_bin_minutes_before_sunset_median": float(gap.median())}


# ------------------------------------------------------------------ 4. outages together
def upset(D: pd.DataFrame, path: Path, min_size: int = 15):
    """UpSet-style plot (drawn directly; upsetplot 0.9 fails under pandas 3): bars = number of
    bins with exactly this combination of sites down, dots = the sites in the combination,
    left bars = bins each site is down in total."""
    combos = D[D.any(axis=1)].apply(lambda r: tuple(r.index[r.to_numpy(bool)]), axis=1).value_counts()
    combos = combos[combos >= min_size]
    sites = list(D.columns)
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 5], height_ratios=[2.2, 1], wspace=0.13, hspace=0.05)
    axb = fig.add_subplot(gs[0, 1])
    axm = fig.add_subplot(gs[1, 1], sharex=axb)
    axs = fig.add_subplot(gs[1, 0], sharey=axm)
    x = np.arange(len(combos))
    axb.bar(x, combos.to_numpy(), color=C[0], width=0.65)
    for xi, v in zip(x, combos.to_numpy()):
        axb.text(xi, v, f"{v}", ha="center", va="bottom", fontsize=7, color=INK2)
    axb.set_ylabel("bins with exactly\nthese sites down")
    axb.tick_params(labelbottom=False)
    axb.grid(axis="x", visible=False)
    for xi, combo in zip(x, combos.index):
        ys = [sites.index(s) for s in combo]
        axm.scatter([xi] * len(sites), range(len(sites)), s=40, color="#e4e3df", zorder=2)
        axm.scatter([xi] * len(ys), ys, s=45, color=INK, zorder=3)
        if len(ys) > 1:
            axm.plot([xi, xi], [min(ys), max(ys)], color=INK, lw=2, zorder=2)
    axm.set_yticks(range(len(sites)))
    axm.tick_params(labelleft=False, left=False)
    axm.set_xticks([])
    axm.grid(False)
    axm.invert_yaxis()
    tot = D.sum()
    axs.barh(range(len(sites)), tot.reindex(sites).to_numpy(), color=MUTED, height=0.6)
    axs.invert_xaxis()
    axs.set_xlabel("bins down (total)")
    axs.yaxis.tick_right()
    axs.set_yticks(range(len(sites)), [f"site {s}" for s in sites])
    axs.tick_params(labelleft=False, labelright=True, right=False, pad=4)
    axs.grid(axis="y", visible=False)
    fig.suptitle(f"Which sites are down together (all target approaches of the site site_down / lanes_down; "
                 f"combinations with ≥ {min_size} bins)", fontsize=10, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def outages_together(d, out: Path):
    c = d["counts_15min"]
    targets = S.target_approaches(d)
    e = c[c["approach_id"].isin(targets)].copy()
    e["site"] = e["approach_id"].str[:4]
    e["down"] = e["reason"].isin(["site_down", "lanes_down"])
    D = e.groupby(["bin", "site"])["down"].all().unstack("site")
    sites = sorted(D.columns)
    upset(D, out / "outages_together_upset.png", min_size=15)

    P = pd.DataFrame(index=sites, columns=sites, dtype=float)
    for A_ in sites:
        for B_ in sites:
            P.loc[A_, B_] = (D[A_] & D[B_]).sum() / max(D[A_].sum(), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(P.to_numpy(float), cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(sites)), sites)
    ax.set_yticks(range(len(sites)), sites)
    for i, j in itertools.product(range(len(sites)), repeat=2):
        v = P.iloc[i, j]
        if i != j:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color=SURFACE if v > 0.55 else INK)
    ax.set_xlabel("site B")
    ax.set_ylabel("site A (given down)")
    ax.set_title("P(B down | A down)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "outages_together_matrix.png")
    plt.close(fig)

    # map: Jaccard of co-failure between sites
    nodes = Mp.nodes_merc(d)
    site_xy = nodes.groupby("site_id")[["sx", "sy"]].first()
    bounds = Mp.corridor_bounds(d)
    fig, ax = plt.subplots(figsize=(8, 10))
    Mp.basemap(ax, bounds)
    for A_, B_ in itertools.combinations(sites, 2):
        j = (D[A_] & D[B_]).sum() / max((D[A_] | D[B_]).sum(), 1)
        if j < 0.03:
            continue
        p, q = site_xy.loc[int(A_)], site_xy.loc[int(B_)]
        ax.plot([p["sx"], q["sx"]], [p["sy"], q["sy"]], color=C[1], lw=1 + 25 * j, alpha=0.65,
                solid_capstyle="round", zorder=5)
        ax.text((p["sx"] + q["sx"]) / 2, (p["sy"] + q["sy"]) / 2, f"{j:.2f}", fontsize=7, zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    for sid, r in site_xy.iterrows():
        if str(sid) in sites:
            ax.scatter(r["sx"], r["sy"], s=110, color=C[0], edgecolor=SURFACE, lw=1.5, zorder=8)
            ax.text(r["sx"] + 220, r["sy"], str(sid), fontsize=8, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_title("Sites that fail together (line width = Jaccard of down bins, shown if ≥ 0.03)")
    Mp.save(fig, out / "outages_together_map", pdf=False)
    return {"pairs_jaccard_top": sorted(
        [(round((D[x] & D[y]).sum() / max((D[x] | D[y]).sum(), 1), 3), x, y)
         for x, y in itertools.combinations(sites, 2)], reverse=True)[:3]}


# ------------------------------------------------------------------ 5. vehicle mix
def vehicle_mix(d, out: Path, other_below=0.02):
    t = d["counts_by_type_15min"]
    t = t[t["approach_id"].isin(S.target_approaches(d))].copy()
    t["vehicle_type"] = t["vehicle_type"].replace({"Pedestrain": "Pedestrian"})
    t["tod"] = t["bin"].dt.hour + t["bin"].dt.minute / 60
    t["day"] = np.where(t["bin"].dt.day_of_week == 6, "Sunday", "Mon–Sat")
    share = t.groupby("vehicle_type")["count"].sum() / t["count"].sum()
    keep = share[share >= other_below].sort_values(ascending=False).index.tolist()
    t["cls"] = np.where(t["vehicle_type"].isin(keep), t["vehicle_type"], "Other")
    order = keep + ["Other"]
    colors = dict(zip(order, C[: len(order) - 1] + [MUTED]))
    ndays = t.groupby("day")["bin"].apply(lambda b: b.dt.date.nunique())
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for j, dayname in enumerate(["Mon–Sat", "Sunday"]):
        g = t[t["day"] == dayname]
        tot = g.groupby(["tod", "cls"])["count"].sum().unstack().reindex(columns=order).fillna(0)
        absolute = tot / ndays[dayname]  # summed over target approaches, per day
        shares = tot.div(tot.sum(axis=1), axis=0)
        for i, (M, lab) in enumerate([(absolute, "vehicles per 15 min (sum over target approaches, mean day)"),
                                      (shares, "share of vehicles")]):
            ax = axes[i, j]
            ax.stackplot(M.index + 0.125, M.T.to_numpy(), colors=[colors[k] for k in order],
                         labels=order, edgecolor=SURFACE, linewidth=0.4)
            _tod_axis(ax)
            ax.set_ylabel(lab, fontsize=8.5)
            if i == 1:
                ax.set_ylim(0, 1)
            ax.set_title(f"{dayname}" + (" (observed bins only)" if i == 0 else ""))
    axes[0, 1].legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Vehicle mix by time of day (camera classifier; classes < {other_below:.0%} grouped as Other)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "vehicle_mix.png")
    plt.close(fig)
    return {"classes": order, "shares": share.sort_values(ascending=False).round(3).head(6).to_dict()}


FIGS = {"corridor_day": corridor_day, "space_time": space_time, "dusk": dusk,
        "outages_together": outages_together, "vehicle_mix": vehicle_mix}
