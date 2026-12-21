"""Maps of the problem representations (Part 2): approach graph, grid, both overlaid, Task B
folds, and an interactive folium map. Entry point: scripts/viz_representations.py."""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from src import splits as S
from src.graph.build import approach_positions, build_graph
from src.grid.build import CHANNELS, build_grid
from src.viz import maps as Mp
from src.viz.eda import C, INK, INK2, MUTED, SURFACE

SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab"]  # 1, 2, 3, 4 approaches per cell


class Ctx:
    """Everything the maps share, built once."""

    def __init__(self, data):
        self.d = data
        self.bounds = Mp.corridor_bounds(data)
        self.roads = Mp.roads_merc(data, self.bounds)
        self.nodes = Mp.nodes_merc(data)
        self.G, self.A, self.order = build_graph(data, "train", "approach")
        self.grid = build_grid(data, 500)
        self.cells = Mp.grid_cells_merc(self.grid, self.bounds)


# ------------------------------------------------------------------ static maps
def graph_map(cx: Ctx, out: Path):
    fig, ax = plt.subplots(figsize=(9, 11))
    Mp.basemap(ax, cx.bounds)
    Mp.draw_roads(ax, cx.roads, color="#7d7c78", alpha=0.75)
    Mp.draw_edges(ax, cx.G, cx.nodes, color=INK, alpha=0.45, wscale=6)
    Mp.draw_nodes(ax, cx.nodes)
    Mp.label_sites(ax, cx.nodes)
    h = Mp.legend_handles([(k, v, "node") for k, v in Mp.CATEGORY_COLOR.items()] +
                          [("movement (train), width ∝ share_of_from ≥ 0.05", INK, 2.5),
                           ("road segment (OSM)", "#7d7c78", 1.5)])
    ax.legend(handles=h, loc="upper left", fontsize=8, frameon=True, facecolor=SURFACE, framealpha=0.92)
    ax.set_title(f"Approach graph: {cx.G.number_of_nodes()} nodes, {cx.G.number_of_edges()} "
                 "directed movement edges (training period)")
    Mp.save(fig, out / "a_graph")


def _cell_patches(ax, cells, occupied_fill=True, lw=0.5, z=3, color=INK2):
    cells.boundary.plot(ax=ax, color=color, linewidth=lw, alpha=0.6, zorder=z)
    if occupied_fill:
        occ = cells[cells["occupied"]]
        for k in range(1, 5):
            occ[occ["n_approaches"] == k].plot(ax=ax, color=SEQ[k - 1], alpha=0.75, zorder=z - 1,
                                               edgecolor=INK, linewidth=0.8)


def grid_map(cx: Ctx, out: Path):
    fig, ax = plt.subplots(figsize=(9, 11))
    Mp.basemap(ax, cx.bounds)
    Mp.draw_roads(ax, cx.roads, color="#7d7c78", alpha=0.7, z=1)
    _cell_patches(ax, cx.cells)
    Mp.label_sites(ax, cx.nodes)
    h = [plt.Rectangle((0, 0), 1, 1, fc=SEQ[k - 1], ec=INK, label=f"{k} approach{'es' if k > 1 else ''}")
         for k in range(1, 5)] + Mp.legend_handles([("500 m cell boundary", INK2, 0.8)])
    ax.legend(handles=h, loc="upper left", fontsize=8, frameon=True, facecolor=SURFACE, framealpha=0.92,
              title="occupied cells")
    g = cx.grid
    ax.set_title(f"500 m grid (UTM 43N): {g.H} × {g.W} = {g.H * g.W} cells, "
                 f"{int(g.cells['occupied'].sum())} occupied ({g.empty_share:.1%} empty)")
    Mp.save(fig, out / "b_grid")


def overlay_map(cx: Ctx, out: Path, zoom_site: int = 3729):
    fig, ax = plt.subplots(figsize=(10, 12))
    Mp.basemap(ax, cx.bounds)
    _cell_patches(ax, cx.cells, lw=0.4, z=2)
    Mp.draw_roads(ax, cx.roads, color="#55544f", alpha=0.85, z=3)
    Mp.draw_edges(ax, cx.G, cx.nodes, color=INK, alpha=0.4, wscale=6)
    Mp.draw_nodes(ax, cx.nodes)
    Mp.label_sites(ax, cx.nodes, size=7)
    # inset: one site, grid cell vs graph nodes
    n = cx.nodes[cx.nodes["site_id"] == zoom_site]
    sx, sy = n["sx"].iloc[0], n["sy"].iloc[0]
    half = 420
    ib = (sx - half, sy - half, sx + half, sy + half)
    ins = ax.inset_axes([0.52, 0.02, 0.46, 0.38])
    Mp.basemap(ins, ib, zoom=16, alpha=0.6)
    roads_in = Mp.roads_merc(cx.d, ib)
    Mp.draw_roads(ins, roads_in, color="#55544f", alpha=0.9, scale=2.2)
    cell = cx.cells[cx.cells["approaches"].apply(lambda v: any(x.startswith(str(zoom_site)) for x in v))]
    cell.plot(ax=ins, color=SEQ[3], alpha=0.25, edgecolor=INK, linewidth=1.6, zorder=3)
    Mp.draw_nodes(ins, n, size=90, arrow_len=95)
    for aid, r in n.iterrows():
        ch = CHANNELS[cx.grid.index[aid][2]]
        h = np.radians(r["heading_deg"])
        ins.text(r["x"] + 150 * np.sin(h), r["y"] + 150 * np.cos(h), f"{aid}\nchannel {ch}",
                 fontsize=7, ha="center", va="center", color=INK, zorder=12,
                 bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))
    ins.set_xlim(ib[0], ib[2])
    ins.set_ylim(ib[1], ib[3])
    ins.text(0.5, 0.98, f"{zoom_site}: grid = 1 cell with 4 direction channels (no turns);\n"
             "graph = 4 separate nodes, linked by observed movements",
             transform=ins.transAxes, ha="center", va="top", fontsize=7.5, color=INK, zorder=20,
             bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=INK, lw=0.6, alpha=0.95))
    for s in ins.spines.values():
        s.set_edgecolor(INK)
        s.set_linewidth(1.2)
    ax.indicate_inset_zoom(ins, edgecolor=INK, alpha=0.8)
    h = Mp.legend_handles([(k, v, "node") for k, v in Mp.CATEGORY_COLOR.items()] +
                          [("approach graph edge (movements)", INK, 2.5), ("road graph (OSM segments)", "#55544f", 1.5)])
    h.append(plt.Rectangle((0, 0), 1, 1, fc=SEQ[2], ec=INK, alpha=0.75, label="occupied 500 m cell"))
    ax.legend(handles=h, loc="upper left", fontsize=8, frameon=True, facecolor=SURFACE, framealpha=0.92)
    ax.set_title("Grid vs graph: 500 m cells, OSM road graph and the approach graph together")
    Mp.save(fig, out / "c_grid_vs_graph_overlay")


def folds_map(cx: Ctx, out: Path):
    folds = S.load_folds()
    fold_of = {a: f.fold for f in folds for a in f.held_out if a != S.NEW_CAMERA}
    n = cx.nodes.copy()
    n["fold"] = n.index.map(fold_of)
    fig, ax = plt.subplots(figsize=(9, 11))
    Mp.basemap(ax, cx.bounds)
    Mp.draw_roads(ax, cx.roads, color="#7d7c78", alpha=0.7)
    for f in folds:
        g = n[(n["fold"] == f.fold) & (n.index != S.NEW_CAMERA)]
        col = C[f.fold % len(C)]
        Mp.draw_nodes(ax, g, colors=col, size=60)
        r = g.iloc[0]
        ax.text(r["sx"] + 200, r["sy"] + 120, f"fold {f.fold}: site {'+'.join(map(str, f.sites))}",
                fontsize=8, color=INK, zorder=12,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=col, lw=1.5, alpha=0.9))
    nc = n.loc[[S.NEW_CAMERA]]
    ax.scatter(nc["x"], nc["y"], s=260, marker="*", color=INK, edgecolor=SURFACE, lw=1, zorder=13)
    ax.text(nc["x"].iloc[0] - 250, nc["y"].iloc[0] - 260, "6808-NS: held out in every fold\n(real new camera)",
            fontsize=8, ha="right", zorder=13,
            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=INK, alpha=0.9))
    ax.set_title("Task B folds: each site group held out once (8 folds)")
    Mp.save(fig, out / "d_task_b_folds")


# ------------------------------------------------------------------ interactive map
def _inline_assets(html: str) -> str:
    """Replace external <script src> / <link href> with inline copies (offline except tiles)."""
    def fetch(url):
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read().decode("utf-8")

    def js(m):
        return f"<script>\n{fetch(m.group(1))}\n</script>"

    def css(m):
        return f"<style>\n{fetch(m.group(1))}\n</style>"

    html = re.sub(r'<script src="(https?://[^"]+)"></script>', js, html)
    html = re.sub(r'<link rel="stylesheet" href="(https?://[^"]+)"/?>', css, html)
    return html


def interactive_map(cx: Ctx, out: Path):
    d = cx.d
    a = d["approaches"].set_index("approach_id")
    c = d["counts_15min"]
    tr = c[S.in_period(c["bin"], "train") & c["observed"]]
    med = tr.groupby("approach_id")["count"].median()
    pos = approach_positions(d["approaches"])
    # keep Leaflet + jQuery (folium's generated code calls $(...)), drop bootstrap / font-awesome,
    # then inline them so the file works offline (apart from the tiles)
    folium.Map.default_js = [("leaflet", "https://cdn.jsdelivr.net/npm/leaflet@1.9.3/dist/leaflet.js"),
                             ("jquery", "https://code.jquery.com/jquery-3.7.1.min.js")]
    folium.Map.default_css = [("leaflet_css", "https://cdn.jsdelivr.net/npm/leaflet@1.9.3/dist/leaflet.css")]
    m = folium.Map(location=[pos["lat"].mean(), pos["lon"].mean()], zoom_start=13, tiles=None,
                   control_scale=True)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        name="basemap: Esri World Gray Canvas", attr=Mp.ATTRIBUTION, max_zoom=16).add_to(m)
    folium.TileLayer("OpenStreetMap", name="basemap: OpenStreetMap (may be refused offline)",
                     attr="© OpenStreetMap contributors", show=False).add_to(m)

    roads = cx.roads.to_crs(4326)[["name", "highway", "lanes_dir", "geometry"]].copy()
    roads["name"] = roads["name"].fillna("")
    roads["lanes_dir"] = roads["lanes_dir"].astype(str)
    fg = folium.FeatureGroup("road segments (OSM, tertiary+)")
    folium.GeoJson(roads.__geo_interface__,
                   style_function=lambda f: {"color": "#55544f", "weight": 2, "opacity": 0.7},
                   popup=folium.GeoJsonPopup(fields=["name", "highway", "lanes_dir"],
                                             aliases=["name", "class", "lanes / direction"])).add_to(fg)
    fg.add_to(m)

    fg = folium.FeatureGroup("movements (train, share ≥ 0.05)")
    for u, v, e in cx.G.edges(data=True):
        folium.PolyLine([(pos.loc[u, "lat"], pos.loc[u, "lon"]), (pos.loc[v, "lat"], pos.loc[v, "lon"])],
                        color=INK, weight=1 + 10 * e["weight"], opacity=0.45,
                        popup=f"{u} → {v}<br>share_of_from {e['weight']:.2f}<br>"
                              f"median travel time {e['median_travel_s'] / 60:.1f} min<br>"
                              f"vehicles (train) {e['vehicles']:,}").add_to(fg)
    fg.add_to(m)

    cells = cx.cells.to_crs(4326)[["row", "col", "n_approaches", "approaches", "geometry"]].copy()
    cells["approaches"] = cells["approaches"].apply(lambda v: ", ".join(v) or "(empty)")
    fg = folium.FeatureGroup("500 m grid cells", show=False)
    folium.GeoJson(cells.__geo_interface__,
                   style_function=lambda f: {"color": INK2, "weight": 0.6,
                                             "fillColor": SEQ[min(f["properties"]["n_approaches"], 4) - 1]
                                             if f["properties"]["n_approaches"] else "#ffffff",
                                             "fillOpacity": 0.55 if f["properties"]["n_approaches"] else 0.0},
                   popup=folium.GeoJsonPopup(fields=["row", "col", "approaches"])).add_to(fg)
    fg.add_to(m)

    fg = folium.FeatureGroup("approach nodes")
    cat = Mp.node_category(d)
    for aid, r in a.iterrows():
        html = ("<table>" + "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in [
            ("approach", aid), ("site", f"{r['site_id']} {r['site_name']}"),
            ("heading", f"{r['heading_deg']}°"), ("night class", r["night_class"]),
            ("core lane cameras", r["core_lane_cameras"]),
            ("observed share", f"{r['observed_share']:.2f}" if pd.notna(r["observed_share"]) else "–"),
            ("median count (train)", f"{med.get(aid, float('nan')):.0f}" if aid in med else "–"),
            ("role", cat[aid])]) + "</table>")
        folium.CircleMarker((pos.loc[aid, "lat"], pos.loc[aid, "lon"]), radius=7, weight=2,
                            color=SURFACE, fill=True, fill_color=Mp.CATEGORY_COLOR[cat[aid]],
                            fill_opacity=0.95, popup=folium.Popup(html, max_width=320),
                            tooltip=aid).add_to(fg)
    fg.add_to(m)

    fg = folium.FeatureGroup("Task B folds", show=False)
    for f in S.load_folds():
        for aid in f.held_out:
            if aid == S.NEW_CAMERA:
                continue
            folium.CircleMarker((pos.loc[aid, "lat"], pos.loc[aid, "lon"]), radius=11, weight=3,
                                color=C[f.fold % len(C)], fill=False,
                                popup=f"fold {f.fold}: sites {f.sites}<br>scored: {', '.join(f.scored)}").add_to(fg)
    folium.CircleMarker((pos.loc[S.NEW_CAMERA, "lat"], pos.loc[S.NEW_CAMERA, "lon"]), radius=14,
                        weight=3, color=INK, fill=False,
                        popup="6808-NS: held out in every fold (real new camera)").add_to(fg)
    fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    html = _inline_assets(m.get_root().render())
    path = out / "map_interactive.html"
    path.write_text(html)
    left = re.findall(r'(?:src|href)="(https?://[^"]+\.(?:js|css))"', html)
    return {"bytes": path.stat().st_size, "external_js_css_left": left}


MAPS = {"graph": graph_map, "grid": grid_map, "overlay": overlay_map, "folds": folds_map,
        "interactive": interactive_map}
