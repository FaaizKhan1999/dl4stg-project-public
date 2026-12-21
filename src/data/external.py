"""PEMS08 external-validation subset in the pilot loader's schema (chunk 12).

    DL4STG_DATASET=pems08  ->  src.dataset.load() returns load_pems08()

Source: data/external/pems08/ (gitignored; public data). PEMS08_series.parquet (flow, occupancy,
speed per 5-minute step and sensor; 17856 steps = 62 days from 1 Jul 2016, 170 sensors) and
PEMS08_edges.parquet (the distance.csv edge list: from_id, to_id, cost = road distance in m),
from the STSGCN authors' release (see docs/notes/external-validation.md for URLs and checksums).
FLOW only.

Subset (deterministic, `subset_nodes()`): the 50 sensors nearest, by shortest road distance over
the distance.csv graph (undirected; a pair listed twice keeps its shorter distance), to the sensor
with the most distinct neighbours (ties: lowest id). Shortest paths may run through sensors
outside the subset; the subset is still connected (each sensor's predecessor on its shortest path
is nearer, hence in the subset).

Tables (the schema of src.data.load.load_pilot, what the shared code reads):
  counts_15min   approach_id "<node:03d>-S" (site = node), bin = 06:00 .. 18:45 of each day
                 (52 bins; the 5-minute flows summed per 15 minutes; bins are the local
                 wall-clock times, labelled PKT like the pilot's), count, observed = True, every
                 flag False (no dark / low_light / uncertain / suspect_low / low_volume),
                 positions_in_service = 1, camera_set constant (no camera changes)
  approaches     neutral static defaults: no road class / heading / lanes / coordinates
                 (road_class "unknown", heading 0, lanes NA, lat = lon = 0), every sensor an
                 eligible target
  adjacency      from_approach, to_approach, distance_m, weight: Gaussian kernel of road distance
                 as in DCRNN, w = exp(-(d / sigma)^2), sigma = std of all distance.csv distances,
                 w < 0.1 set to 0; directed as listed in distance.csv; within the subset
  adjacency_paths  sensitivity graph: the same kernel on shortest road distances between every
                 pair (sigma = their std), see adjacency()
  movements, travel_times_15min, road_segments, counts_by_type_15min: empty (none exist)
"""
from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW = REPO_ROOT / "data" / "external" / "pems08"
TZ = "Asia/Karachi"
START = pd.Timestamp("2016-07-01")
STEPS_PER_DAY = 288
N_DAYS = 62
N_SUBSET = 50
FIRST_STEP, LAST_STEP = 6 * 12, 19 * 12          # 06:00 .. 18:55 (5-minute steps)
KERNEL_THRESHOLD = 0.1


def node_id(n: int) -> str:
    return f"{int(n):03d}-S"


def raw_flow() -> np.ndarray:
    """[17856, 170] flow (vehicles per 5 minutes)."""
    s = pd.read_parquet(RAW / "PEMS08_series.parquet")
    X = np.stack(s["flow"].to_numpy()).astype(float)
    if X.shape != (N_DAYS * STEPS_PER_DAY, 170):
        raise ValueError(f"unexpected PEMS08 shape {X.shape}")
    return X


def edges() -> pd.DataFrame:
    """distance.csv edge list; a (from, to) pair listed more than once keeps its shortest distance."""
    e = pd.read_parquet(RAW / "PEMS08_edges.parquet").astype({"from_id": int, "to_id": int})
    return e.groupby(["from_id", "to_id"], as_index=False)["cost"].min()


def subset_nodes(n: int = N_SUBSET) -> list[int]:
    """The n sensors nearest (shortest road distance, undirected) to the best-connected sensor."""
    e = edges()
    nb: dict[int, dict[int, float]] = {}
    for a, b, c in zip(e["from_id"], e["to_id"], e["cost"]):
        for u, v in ((a, b), (b, a)):
            nb.setdefault(u, {})
            nb[u][v] = min(c, nb[u].get(v, np.inf))
    start = min(nb, key=lambda u: (-len(nb[u]), u))
    dist, done, heap = {start: 0.0}, [], [(0.0, start)]
    while heap and len(done) < n:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.append(u)
        for v, c in sorted(nb[u].items()):
            if d + c < dist.get(v, np.inf):
                dist[v] = d + c
                heapq.heappush(heap, (d + c, v))
    return done


def _shortest_paths(nodes: list[int]) -> np.ndarray:
    """[n, n] shortest DIRECTED road distance over the whole distance.csv graph (inf if none)."""
    e = edges()
    nb: dict[int, dict[int, float]] = {}
    for a, b, c in zip(e["from_id"], e["to_id"], e["cost"]):
        nb.setdefault(a, {})[b] = min(c, nb.get(a, {}).get(b, np.inf))
    D = np.full((len(nodes), len(nodes)), np.inf)
    for i, u in enumerate(nodes):
        dist, done, heap = {u: 0.0}, set(), [(0.0, u)]
        while heap:
            d, x = heapq.heappop(heap)
            if x in done:
                continue
            done.add(x)
            for v, c in sorted(nb.get(x, {}).items()):
                if d + c < dist.get(v, np.inf):
                    dist[v] = d + c
                    heapq.heappush(heap, (d + c, v))
        D[i] = [dist.get(v, np.inf) for v in nodes]
    return D


def adjacency(nodes: list[int], kind: str = "edges") -> pd.DataFrame:
    """Gaussian road-distance kernel (DCRNN): w = exp(-(d / sigma)^2), w < 0.1 -> 0, directed.
    kind "edges" (the specified graph): d = the distance.csv distance of a LISTED pair, sigma = std
    of all distance.csv distances. kind "paths" (sensitivity): d = shortest directed road distance
    between every pair of subset sensors over the whole network, sigma = std of those distances
    (DCRNN's pairwise road-network distance)."""
    if kind == "edges":
        e = edges()
        sigma = float(e["cost"].std())
        e = e[e["from_id"].isin(nodes) & e["to_id"].isin(nodes) & (e["from_id"] != e["to_id"])]
        f, t, d = e["from_id"].to_numpy(), e["to_id"].to_numpy(), e["cost"].to_numpy()
    else:
        D = _shortest_paths(nodes)
        ok = np.isfinite(D) & ~np.eye(len(nodes), dtype=bool)
        sigma = float(D[ok].std())
        i, j = np.nonzero(ok)
        f, t, d = np.asarray(nodes)[i], np.asarray(nodes)[j], D[i, j]
    w = np.exp(-(d / sigma) ** 2)
    keep = w >= KERNEL_THRESHOLD
    return pd.DataFrame({"from_approach": [node_id(x) for x in f[keep]], "to_approach": [node_id(x) for x in t[keep]],
                         "distance_m": d[keep], "weight": w[keep]}).assign(sigma_m=sigma)


def load_pems08() -> dict[str, pd.DataFrame]:
    nodes = subset_nodes()
    X = raw_flow()[:, nodes].reshape(N_DAYS, STEPS_PER_DAY, len(nodes))[:, FIRST_STEP:LAST_STEP]
    Q = X.reshape(N_DAYS, 52, 3, len(nodes)).sum(2)                     # [day, bin, node]
    ids = [node_id(n) for n in nodes]
    order = np.argsort(ids)
    ids = [ids[i] for i in order]
    Q = Q[:, :, order]
    day0 = pd.Timestamp(START, tz=TZ)
    bins = pd.DatetimeIndex([day0 + pd.Timedelta(days=d, minutes=360 + 15 * k)
                             for d in range(N_DAYS) for k in range(52)])
    n_b = len(bins)
    c = pd.DataFrame({
        "approach_id": np.repeat(ids, n_b),
        "bin": np.tile(bins, len(ids)),
        "count": Q.reshape(n_b, len(ids)).T.ravel(),
    })
    c["observed"] = True
    c["reason"] = "observed"
    for col in ("eligible_target",):
        c[col] = True
    for col in ("uncertain", "suspect_low", "low_volume", "low_light", "dark"):
        c[col] = False
    c["positions_in_service"] = 1
    c["camera_set"] = c["approach_id"] + "|pems"
    a = pd.DataFrame({"approach_id": ids, "site_id": [int(x[:3]) for x in ids],
                      "site_name": [f"PEMS08 sensor {int(x[:3])}" for x in ids],
                      "lat": 0.0, "lon": 0.0, "direction_code": "S", "heading_deg": 0,
                      "heading_verified": False, "osm_segment_id": pd.array([pd.NA] * len(ids), "Int64"),
                      "road_name": "unknown", "road_class": "unknown",
                      "road_lanes_osm": pd.array([pd.NA] * len(ids), "Float64"), "road_match": "none",
                      "road_match_needs_review": False, "lane_cameras": 1, "core_lane_cameras": 1,
                      "night_class": "unknown", "eligible_target": True})
    mv = pd.DataFrame({"from_approach": pd.Series(dtype=str), "to_approach": pd.Series(dtype=str),
                       "vehicles": pd.Series(dtype="int64"), "median_travel_s": pd.Series(dtype=float),
                       "share_of_from": pd.Series(dtype=float)})
    tt = pd.DataFrame({"from_approach": pd.Series(dtype=str), "to_approach": pd.Series(dtype=str),
                       "bin": pd.Series(dtype=f"datetime64[us, {TZ}]"), "vehicles": pd.Series(dtype="int64"),
                       "median_s": pd.Series(dtype=float), "p10_s": pd.Series(dtype=float),
                       "p90_s": pd.Series(dtype=float)})
    empty = pd.DataFrame()
    return {"approaches": a, "counts_15min": c, "movements": mv, "travel_times_15min": tt,
            "road_segments": empty, "counts_by_type_15min": empty, "vehicle_types": empty,
            "adjacency": adjacency(nodes, "edges"), "adjacency_paths": adjacency(nodes, "paths")}
