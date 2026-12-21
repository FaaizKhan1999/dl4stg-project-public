"""Uniform grid representation for Phase 1 (UTM 43N, EPSG:32643).

    grid = build_grid(data, cell_m=500)
    grid.cells            GeoDataFrame: row, col, geometry, occupied, n_approaches, approaches
    grid.index            approach_id -> (row, col, channel)    channel: 0=N 1=E 2=S 3=W
    X, M = grid.to_tensor(values)   # values: approach x bin DataFrame -> (T, 4, H, W) + mask

Row 0 is the northern edge. Several approaches in the same cell and channel are summed, and the
cell counts as observed only if all of them are observed.
"""
from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import box

UTM = "EPSG:32643"
CHANNELS = ("N", "E", "S", "W")


def heading_channel(heading_deg) -> np.ndarray:
    """N: [315, 45), E: [45, 135), S: [135, 225), W: [225, 315)."""
    h = np.asarray(heading_deg, float) % 360
    return (((h + 45) % 360) // 90).astype(int)


@dataclass
class Grid:
    cells: gpd.GeoDataFrame
    index: dict
    H: int
    W: int
    cell_m: float
    origin: tuple[float, float]  # (x_min, y_max) in UTM

    def crop(self, pad: int = 1) -> "Grid":
        """The bounding box of the occupied cells plus `pad` cells on every side (clipped to the
        grid); rows / cols of cells and index are renumbered from 0, the origin moves with them."""
        occ = self.cells[self.cells["occupied"]]
        r0 = max(int(occ["row"].min()) - pad, 0)
        r1 = min(int(occ["row"].max()) + pad, self.H - 1)
        c0 = max(int(occ["col"].min()) - pad, 0)
        c1 = min(int(occ["col"].max()) + pad, self.W - 1)
        keep = self.cells["row"].between(r0, r1) & self.cells["col"].between(c0, c1)
        cells = self.cells[keep].copy()
        cells["row"] -= r0
        cells["col"] -= c0
        cells = cells.sort_values(["row", "col"]).reset_index(drop=True)
        index = {a: (r - r0, c - c0, k) for a, (r, c, k) in self.index.items()}
        x0, y1 = self.origin
        return Grid(cells, index, r1 - r0 + 1, c1 - c0 + 1, self.cell_m,
                    (x0 + c0 * self.cell_m, y1 - r0 * self.cell_m))

    @property
    def empty_share(self) -> float:
        return float(1 - self.cells["occupied"].mean())

    def to_tensor(self, values: pd.DataFrame, dtype=np.float32):
        """values: index approach_id, columns bins, NaN = unobserved.
        Returns X (T, 4, H, W) with summed counts and M (T, 4, H, W) observed mask."""
        T = values.shape[1]
        X = np.zeros((T, len(CHANNELS), self.H, self.W), dtype)
        n_mem = np.zeros((len(CHANNELS), self.H, self.W), int)
        n_obs = np.zeros((T, len(CHANNELS), self.H, self.W), int)
        for aid, (r, c, ch) in self.index.items():
            if aid not in values.index:
                continue
            v = values.loc[aid].to_numpy(float)
            ok = np.isfinite(v)
            X[:, ch, r, c] += np.where(ok, v, 0).astype(dtype)
            n_obs[:, ch, r, c] += ok
            n_mem[ch, r, c] += 1
        M = (n_mem[None] > 0) & (n_obs == n_mem[None])
        X[~M] = np.nan
        return X, M


def build_grid(data: dict, cell_m: float = 500.0, buffer_m: float = 1000.0) -> Grid:
    a = data["approaches"]
    pts = gpd.GeoSeries(gpd.points_from_xy(a["lon"], a["lat"]), crs=4326).to_crs(UTM)
    roads = gpd.GeoSeries(data["road_segments"]["geometry_wkt"].map(wkt.loads), crs=4326).to_crs(UTM)
    xmin, ymin, xmax, ymax = np.r_[np.minimum(pts.total_bounds[:2], roads.total_bounds[:2]),
                                   np.maximum(pts.total_bounds[2:], roads.total_bounds[2:])]
    xmin, ymin = xmin - buffer_m, ymin - buffer_m
    xmax, ymax = xmax + buffer_m, ymax + buffer_m
    # snap the origin to the cell size so cell edges are round numbers
    xmin, ymax = np.floor(xmin / cell_m) * cell_m, np.ceil(ymax / cell_m) * cell_m
    W = int(np.ceil((xmax - xmin) / cell_m))
    H = int(np.ceil((ymax - ymin) / cell_m))

    rows = np.floor((ymax - pts.y.to_numpy()) / cell_m).astype(int)
    cols = np.floor((pts.x.to_numpy() - xmin) / cell_m).astype(int)
    ch = heading_channel(a["heading_deg"])
    index = {aid: (int(r), int(c), int(k)) for aid, r, c, k in zip(a["approach_id"], rows, cols, ch)}

    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    geom = [box(xmin + c * cell_m, ymax - (r + 1) * cell_m, xmin + (c + 1) * cell_m, ymax - r * cell_m)
            for r, c in zip(rr, cc)]
    cells = gpd.GeoDataFrame({"row": rr, "col": cc}, geometry=geom, crs=UTM)
    members = pd.Series(index).apply(lambda t: (t[0], t[1]))
    by_cell = {}
    for aid, rc in members.items():
        by_cell.setdefault(rc, []).append(aid)
    cells["approaches"] = [sorted(by_cell.get((r, c), [])) for r, c in zip(rr, cc)]
    cells["n_approaches"] = cells["approaches"].str.len()
    cells["occupied"] = cells["n_approaches"] > 0
    return Grid(cells, index, H, W, cell_m, (xmin, ymax))
