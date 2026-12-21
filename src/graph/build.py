"""Graph representations for Phase 2.

    G, A, nodes = build_graph(data, "train", kind="approach")   # 22 approaches, movements edges
    G, A, nodes = build_graph(data, "train", kind="road")       # OSM segments, connectivity

Both return a networkx DiGraph, a weighted adjacency matrix (dense numpy for "approach",
scipy.sparse CSR for "road") and the node order of that matrix.

Approach graph: edges from plate-matched movements in `train_period` ONLY (recomputed from
travel_times_15min), weight = share_of_from, kept if share >= min_share.
Road graph: nodes are directed OSM segments; segment a -> b when a.to_node == b.from_node
(U-turns onto the twin segment excluded); approaches are attached to their osm_segment_id.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.splits import in_period

OFFSET_M = 35.0  # approach nodes drawn this far from the site centre, along the heading


def approach_positions(approaches: pd.DataFrame, offset_m: float = OFFSET_M) -> pd.DataFrame:
    """lat/lon of each approach node: the site, shifted `offset_m` along the heading."""
    a = approaches.set_index("approach_id")
    h = np.radians(a["heading_deg"].astype(float))
    dlat = offset_m * np.cos(h) / 110_570
    dlon = offset_m * np.sin(h) / (111_320 * np.cos(np.radians(a["lat"].astype(float))))
    return pd.DataFrame({"lat": a["lat"] + dlat, "lon": a["lon"] + dlon,
                         "site_lat": a["lat"], "site_lon": a["lon"]}, index=a.index)


def period_movements(data: dict, period="train") -> pd.DataFrame:
    """movements recomputed from travel_times in `period` only (vehicles, share_of_from,
    vehicle-weighted median of the per-bin median travel times)."""
    tt = data["travel_times_15min"]
    tt = tt[in_period(tt["bin"], period)]
    keys = ["from_approach", "to_approach"]

    def wmed(g):
        g = g.sort_values("median_s")
        cw = g["vehicles"].cumsum().to_numpy()
        return float(g["median_s"].iloc[int(np.searchsorted(cw, cw[-1] / 2))])

    mv = tt.groupby(keys)["vehicles"].sum().reset_index()
    mv = mv.join(tt.groupby(keys)[["median_s", "vehicles"]].apply(wmed).rename("median_travel_s"),
                 on=keys)
    mv["share_of_from"] = mv["vehicles"] / mv.groupby("from_approach")["vehicles"].transform("sum")
    return mv


def _approach_graph(data, train_period, min_share):
    a = data["approaches"]
    pos = approach_positions(a)
    nodes = sorted(a["approach_id"])
    G = nx.DiGraph()
    for r in a.itertuples():
        G.add_node(r.approach_id, site_id=int(r.site_id), heading_deg=float(r.heading_deg),
                   lat=float(pos.loc[r.approach_id, "lat"]), lon=float(pos.loc[r.approach_id, "lon"]),
                   road_class=r.road_class, osm_segment_id=r.osm_segment_id)
    mv = period_movements(data, train_period)
    mv = mv[(mv["share_of_from"] >= min_share) & (mv["from_approach"] != mv["to_approach"])]
    for r in mv.itertuples():
        G.add_edge(r.from_approach, r.to_approach, weight=float(r.share_of_from),
                   median_travel_s=float(r.median_travel_s), vehicles=int(r.vehicles))
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    return G, A, nodes


def _road_graph(data):
    rs = data["road_segments"]
    nodes = rs["seg_id"].astype(int).tolist()
    idx = {s: i for i, s in enumerate(nodes)}
    # successors: a.to_node == b.from_node, not the twin (U-turn)
    out = rs[["seg_id", "to_node", "twin_seg_id"]].merge(
        rs[["seg_id", "from_node"]], left_on="to_node", right_on="from_node", suffixes=("", "_b"))
    out = out[(out["seg_id_b"] != out["seg_id"]) &
              (out["twin_seg_id"].isna() | (out["seg_id_b"] != out["twin_seg_id"]))]
    attached = data["approaches"].groupby("osm_segment_id")["approach_id"].apply(list)
    G = nx.DiGraph()
    for r in rs.itertuples():
        G.add_node(int(r.seg_id), highway=r.highway, name=r.name, length_m=float(r.length_m),
                   lanes_dir=r.lanes_dir, bearing_deg=r.bearing_deg,
                   approaches=attached.get(r.seg_id, []))
    G.add_edges_from(zip(out["seg_id"].astype(int), out["seg_id_b"].astype(int)), weight=1.0)
    rows = out["seg_id"].map(idx).to_numpy()
    cols = out["seg_id_b"].map(idx).to_numpy()
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nodes), len(nodes)))
    return G, A, nodes


def build_graph(data: dict, train_period="train", kind: str = "approach",
                min_share: float = 0.05):
    """Return (networkx.DiGraph, weighted adjacency, node order). See module docstring."""
    if kind == "approach":
        return _approach_graph(data, train_period, min_share)
    if kind == "road":
        return _road_graph(data)
    raise ValueError(kind)
