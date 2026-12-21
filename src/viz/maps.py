"""Map helpers: OpenStreetMap basemap (contextily), roads, approach nodes, movements, grid cells.

All drawing happens in Web Mercator (EPSG:3857). Tiles are cached in TILE_CACHE.
Aggregated data only: nodes, edges and cells; no per-vehicle information.
"""
from __future__ import annotations

import os
from pathlib import Path

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from shapely import wkt
from shapely.geometry import LineString, Point

from src import splits as S
from src.graph.build import approach_positions, build_graph
from src.viz.eda import C, INK, INK2, MUTED, SURFACE

MERC = "EPSG:3857"
TILE_CACHE = Path(os.environ.get("DL4STG_TILE_CACHE", Path.home() / ".cache" / "dl4stg_tiles"))
# OpenStreetMap's own tile servers refuse contextily's default client (tile usage policy) and
# CARTO now needs an API key, so the static maps use Esri's keyless World Gray Canvas.
TILES = ctx.providers.Esri.WorldGrayCanvas
ATTRIBUTION = "Basemap: Esri World Gray Canvas (Esri, HERE, Garmin, © OpenStreetMap contributors)"
ROAD_STYLE = {"motorway": 2.2, "trunk": 2.0, "primary": 1.6, "secondary": 1.1, "tertiary": 0.7}

# node categories (fixed colours)
CATEGORY_COLOR = {"target": C[0], "input only": C[1], "6808-NS (new camera)": C[7],
                  "no cameras": "#9a9994"}


def node_category(data) -> pd.Series:
    a = data["approaches"].set_index("approach_id")
    targets = set(S.target_approaches(data))
    cat = pd.Series("input only", index=a.index)
    cat[a["lane_cameras"] == 0] = "no cameras"
    cat[cat.index.isin(targets)] = "target"
    cat[S.NEW_CAMERA] = "6808-NS (new camera)"
    return cat


def corridor_bounds(data, pad_m: float = 900) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) in Web Mercator around all sites."""
    a = data["approaches"]
    p = gpd.GeoSeries(gpd.points_from_xy(a["lon"], a["lat"]), crs=4326).to_crs(MERC)
    x0, y0, x1, y1 = p.total_bounds
    return x0 - pad_m, y0 - pad_m, x1 + pad_m, y1 + pad_m


def roads_merc(data, bounds=None, classes=tuple(ROAD_STYLE) + ("motorway_link", "trunk_link",
                                                                "primary_link", "secondary_link")):
    rs = data["road_segments"]
    rs = rs[rs["highway"].isin(classes)]
    g = gpd.GeoDataFrame(rs.drop(columns=["geometry_wkt"]),
                         geometry=rs["geometry_wkt"].map(wkt.loads), crs=4326).to_crs(MERC)
    if bounds is not None:
        g = g.cx[bounds[0]:bounds[2], bounds[1]:bounds[3]]
    return g


def nodes_merc(data) -> gpd.GeoDataFrame:
    pos = approach_positions(data["approaches"])
    a = data["approaches"].set_index("approach_id")
    g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(pos["lon"], pos["lat"]), crs=4326).to_crs(MERC)
    site = gpd.GeoSeries(gpd.points_from_xy(pos["site_lon"], pos["site_lat"]), index=pos.index,
                         crs=4326).to_crs(MERC)
    g["sx"], g["sy"] = site.x, site.y
    g["x"], g["y"] = g.geometry.x, g.geometry.y
    g["category"] = node_category(data)
    return g


def basemap(ax, bounds, zoom="auto", alpha=0.55):
    TILE_CACHE.mkdir(parents=True, exist_ok=True)
    ctx.set_cache_dir(str(TILE_CACHE))
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ctx.add_basemap(ax, crs=MERC, source=TILES, zoom=zoom, alpha=alpha,
                    attribution=ATTRIBUTION, attribution_size=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_aspect("equal")


def draw_roads(ax, roads, color="#6f6e6a", alpha=0.8, scale=1.0, z=2):
    for hw, g in roads.groupby("highway"):
        w = ROAD_STYLE.get(hw.replace("_link", ""), 0.5) * (0.6 if hw.endswith("_link") else 1) * scale
        g.plot(ax=ax, color=color, linewidth=w, alpha=alpha, zorder=z)


def draw_nodes(ax, nodes, color_by="category", colors=None, size=55, arrows=True,
               arrow_len=110, z=8, edgecolor=SURFACE):
    colors = colors or CATEGORY_COLOR
    for _, r in nodes.iterrows():
        col = colors.get(r[color_by], INK) if isinstance(colors, dict) else colors
        if arrows:
            h = np.radians(r["heading_deg"])
            ax.add_patch(FancyArrowPatch((r["x"], r["y"]), (r["x"] + arrow_len * np.sin(h),
                                                            r["y"] + arrow_len * np.cos(h)),
                                         arrowstyle="-|>", mutation_scale=9, lw=1.4, color=col,
                                         zorder=z - 1))
        ax.scatter(r["x"], r["y"], s=size, color=col, edgecolor=edgecolor, lw=1.2, zorder=z)


def draw_edges(ax, G, nodes, color=INK, alpha=0.55, wscale=7.0, rad=0.15, z=6):
    for u, v, e in G.edges(data=True):
        p, q = nodes.loc[u], nodes.loc[v]
        ax.add_patch(FancyArrowPatch((p["x"], p["y"]), (q["x"], q["y"]),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=8, lw=0.3 + wscale * e["weight"], color=color,
                                     alpha=alpha, shrinkA=5, shrinkB=5, zorder=z))


def label_sites(ax, nodes, offset=(180, -160), size=8, only=None):
    """Site id + name next to each site (offset in metres)."""
    for sid, g in nodes.groupby("site_id"):
        if only is not None and sid not in only:
            continue
        r = g.iloc[0]
        ax.text(r["sx"] + offset[0], r["sy"] + offset[1], f"{sid} {r['site_name']}",
                fontsize=size, color=INK, zorder=12,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))


def legend_handles(items):
    """items: list of (label, color, kind) with kind in {'node', 'line'}."""
    out = []
    for lab, col, kind in items:
        if kind == "node":
            out.append(plt.Line2D([], [], marker="o", ls="", color=col, markeredgecolor=SURFACE,
                                  markersize=8, label=lab))
        else:
            out.append(plt.Line2D([], [], color=col, lw=kind if isinstance(kind, float) else 2,
                                  label=lab))
    return out


def grid_cells_merc(grid, bounds=None):
    g = grid.cells.to_crs(MERC)
    if bounds is not None:
        g = g.cx[bounds[0]:bounds[2], bounds[1]:bounds[3]]
    return g


def save(fig, path: Path, pdf=True, map_axes=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if map_axes:  # geopandas adds "Easting/Northing" labels; maps carry no axis labels
        for ax in list(fig.axes) + [c for a in fig.axes for c in a.child_axes]:
            if not ax.get_xticks().size:
                ax.set_xlabel("")
                ax.set_ylabel("")
    fig.savefig(path.with_suffix(".png"))
    if pdf:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
