"""Capture rates of the pilot's approaches and capture-corrected evaluation (chunk 13).

A camera reads only part of the traffic that passes it (missed plates, uncovered lanes). Counts
are therefore camera-observed volume, c_B x true volume. This module estimates c_B.

1. Capture-recapture from movements (main). For an ordered triple (A, B, C) of approaches at three
   different sites, with B on the shortest road path from A's segment to C's segment (directed
   OSM road graph, src.graph.build's successor rule: no U-turn onto the twin segment):
       c_B = n(A->B) share(B->C) / [ n(A->B) share(B->C) + n(A->C) ]
   n(.) are training-period hops (a plate read at one approach and next at another within 45
   minutes; travel_times_15min), share(B->C) = n(B->C) / n(B->any). n(A->B) share(B->C)
   estimates the vehicles seen at A, B and C; n(A->C) the vehicles seen at A and C but missed at B.
   Assumptions:
   - detections at A, B and C are independent;
   - every vehicle going from A to C passes B's camera (no exit and re-entry, no bypass);
   - B's onward split share(B->C) is the same for vehicles that came from A;
   - hops are next reads (movements = next approaches; see the pilot README).
   Only departure bins where B's camera is main-scorable (observed, not dark, not low_light) are
   counted, so the estimate is B's capture under the conditions it is scored in, and B's outages
   are not counted as misses.

   Validity of a triple. In the OSM graph a bypass of B within 1.5 x the shortest path exists for
   EVERY candidate triple, even after removing B's whole carriageway within 150 m (a city grid
   always has a way round the block), so a distance rule would exclude everything. A triple is
   kept when B is on the shortest path AND the direct A->C hops take about as long as going via
   B: |median t(A->C) / (median t(A->B) + median t(B->C)) - 1| <= TT_TOL. A vehicle that detoured
   round B would take longer. The detour ratio is reported for every triple.

   Pooling: per B, numerators and denominators summed over its valid triples. CI: bootstrap over
   training days (2000 resamples, the days' hop counts resampled with replacement). An approach
   with fewer than MIN_SUPPORT estimated recaptures (sum of n(A->B) share(B->C) + n(A->C)), or
   that is not a scored target, has no estimate ("n/a").

2. Lane-coverage proxy: core_lane_cameras / lanes_dir of the approach's OSM segment, where tagged.

3. Corrected counts = count / c_B for approaches with an estimate (others unchanged).
"""
from __future__ import annotations

import itertools
import re

import networkx as nx
import numpy as np
import pandas as pd

from src import splits as S

TT_TOL = 0.2
DETOUR_MAX = 1.5
CUT_RADIUS_M = 150
CUT_ANGLE = 60
MIN_SUPPORT = 200
N_BOOT = 2000


def road_graph(d: dict) -> nx.DiGraph:
    """Directed segment graph: an edge a -> b when a.to_node == b.from_node and b is not a's twin;
    weight = b's length (m)."""
    rs = d["road_segments"]
    L = dict(zip(rs["seg_id"].astype(int), rs["length_m"]))
    out = rs[["seg_id", "to_node", "twin_seg_id"]].merge(rs[["seg_id", "from_node"]], left_on="to_node",
                                                         right_on="from_node", suffixes=("", "_b"))
    out = out[(out["seg_id_b"] != out["seg_id"]) & (out["twin_seg_id"].isna() | (out["seg_id_b"] != out["twin_seg_id"]))]
    G = nx.DiGraph()
    G.add_weighted_edges_from(zip(out["seg_id"].astype(int), out["seg_id_b"].astype(int),
                                  out["seg_id_b"].astype(int).map(L)))
    return G


def _midpoints(rs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    xy = rs["geometry_wkt"].map(lambda w: np.array([[float(x), float(y)] for x, y in
                                                     re.findall(r"([-\d.]+) ([-\d.]+)", w)]).mean(0))
    return np.array([p[0] for p in xy]), np.array([p[1] for p in xy])


def carriageway_cut(d: dict, approach: str, mx=None, my=None) -> set[int]:
    """B's segment and every segment within CUT_RADIUS_M of B's site whose bearing is within
    CUT_ANGLE of B's segment (B's carriageway around the camera)."""
    a = d["approaches"].set_index("approach_id")
    rs = d["road_segments"]
    if mx is None:
        mx, my = _midpoints(rs)
    seg = int(a.loc[approach, "osm_segment_id"])
    b0 = float(rs.loc[rs["seg_id"] == seg, "bearing_deg"].iloc[0])
    lat, lon = a.loc[approach, "lat"], a.loc[approach, "lon"]
    dist = np.hypot((mx - lon) * 111320 * np.cos(np.radians(lat)), (my - lat) * 110570)
    dang = np.abs(((rs["bearing_deg"].to_numpy() - b0) + 180) % 360 - 180)
    return set(rs["seg_id"][(dist <= CUT_RADIUS_M) & (dang <= CUT_ANGLE)].astype(int)) | {seg}


def triples(d: dict) -> pd.DataFrame:
    """Every ordered triple (A, B, C) at three sites with all three training-period hops observed
    and B's segment on the shortest A -> C road path; with the detour ratio (shortest path avoiding
    B's carriageway / shortest path), the travel-time ratio and `valid`."""
    a = d["approaches"].set_index("approach_id")
    mv, _ = S.train_movements(d)
    n = {(f, t): v for f, t, v in zip(mv["from_approach"], mv["to_approach"], mv["vehicles"])}
    share = {(f, t): v for f, t, v in zip(mv["from_approach"], mv["to_approach"], mv["share_of_from"])}
    med = {(f, t): v for f, t, v in zip(mv["from_approach"], mv["to_approach"], mv["median_travel_s"])}
    seg, site = a["osm_segment_id"].astype(int), a["site_id"]
    G = road_graph(d)
    mx, my = _midpoints(d["road_segments"])
    cuts, paths, rows = {}, {}, []
    for A, B, C in itertools.permutations(a.index, 3):
        if len({site[A], site[B], site[C]}) < 3 or not all(k in n for k in ((A, B), (B, C), (A, C))):
            continue
        key = (seg[A], seg[C])
        if key not in paths:
            try:
                p = nx.dijkstra_path(G, *key)
                paths[key] = (set(p), nx.path_weight(G, p, "weight"))
            except nx.NetworkXNoPath:
                paths[key] = None
        if paths[key] is None or seg[B] not in paths[key][0]:
            continue
        if B not in cuts:
            cuts[B] = carriageway_cut(d, B, mx, my)
        cb = cuts[B] - {seg[A], seg[C]}
        try:
            alt = nx.dijkstra_path_length(G, *key, weight=lambda u, v, e: None if u in cb or v in cb else e["weight"])
        except nx.NetworkXNoPath:
            alt = np.inf
        ttr = med[(A, C)] / (med[(A, B)] + med[(B, C)])
        rows.append({"A": A, "B": B, "C": C, "n_AB": n[(A, B)], "share_BC": share[(B, C)], "n_AC": n[(A, C)],
                     "path_m": paths[key][1], "detour_ratio": alt / paths[key][1], "tt_ratio": ttr,
                     "valid": bool(abs(ttr - 1) <= TT_TOL)})
    return pd.DataFrame(rows)


def _daily(tt: pd.DataFrame, days, f: str, t: str | None, ok: set) -> np.ndarray:
    g = tt[tt["from_approach"] == f]
    if t is not None:
        g = g[g["to_approach"] == t]
    g = g[g["key"].isin(ok)]
    return g.groupby("day")["vehicles"].sum().reindex(days, fill_value=0).to_numpy(float)


def estimates(d: dict, T: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Per approach B with a valid triple: c_B (pooled over its valid triples), the 95 % day-bootstrap
    CI, the number of triples, the support (estimated recaptures) and `estimate` (False -> n/a)."""
    tt = d["travel_times_15min"]
    tt = tt[S.in_period(tt["bin"], "train")].copy()
    tt["day"] = tt["bin"].dt.tz_localize(None).dt.normalize()
    c = d["counts_15min"]
    main = c[c["observed"] & ~c["dark"] & ~c["low_light"]]
    days = np.array(sorted(tt["day"].unique()))
    targets = set(S.load_targets())
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n_boot).astype(float)
    rows = []
    for B, g in T[T["valid"]].groupby("B"):
        ok = set(main.loc[main["approach_id"] == B, "bin"])
        tt["key"] = tt["bin"]
        allB = _daily(tt, days, B, None, ok)
        parts = [(_daily(tt, days, r.A, r.B, ok), _daily(tt, days, r.B, r.C, ok), _daily(tt, days, r.A, r.C, ok))
                 for r in g.itertuples()]
        AB, BC, AC = (np.stack(x) for x in zip(*parts))           # [triples, days]

        def est(w):                                              # w [k, days] -> [k]
            sB = w @ allB
            with np.errstate(invalid="ignore", divide="ignore"):
                num = ((AB @ w.T) * (BC @ w.T)).sum(0) / sB
            den = num + (AC @ w.T).sum(0)
            return num / den, num, den
        c0, num0, den0 = (x[0] for x in est(np.ones((1, len(days)))))
        bs = est(W)[0]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rows.append({"approach_id": B, "c_hat": c0, "ci_lo": lo, "ci_hi": hi, "n_triples": len(g),
                     "support": den0, "recaptured": num0, "missed": den0 - num0, "target": B in targets,
                     "estimate": bool(B in targets and den0 >= MIN_SUPPORT and np.isfinite(c0))})
    return pd.DataFrame(rows)


def lane_proxy(d: dict) -> pd.Series:
    """core_lane_cameras / lanes_dir of the approach's OSM segment (NaN where not tagged)."""
    a = d["approaches"].set_index("approach_id")
    lanes = d["road_segments"].set_index("seg_id")["lanes_dir"]
    ld = a["osm_segment_id"].map(lambda s: lanes.get(int(s), np.nan))
    return (a["core_lane_cameras"] / ld).where(ld > 0)


def corrected_data(d: dict, c_hat: dict) -> dict:
    """A copy of the pilot with count / c_B for every approach in c_hat (others unchanged)."""
    out = dict(d)
    cc = d["counts_15min"].copy()
    f = cc["approach_id"].map(c_hat).fillna(1.0).to_numpy(float)
    cc["count"] = cc["count"] / f
    out["counts_15min"] = cc
    return out


def scaled_bootstrap(frames_a: dict, frames_b: dict, factor: dict, approaches, groups=("pooled",),
                     n: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    """Paired day-block bootstrap (as evaluate.paired_bootstrap) of WAPE and MAE differences on the
    rows of `approaches`, with y and |e| multiplied by factor[approach] (1 / c_B: true volume).
    frames_*: evaluate._day_errors output; a run's metric is the mean over its frames."""
    from src.data.load import TZ
    sel_frames = []
    for fr in (frames_a, frames_b):
        out = {}
        for k, f in fr.items():
            f = f[f["approach_id"].isin(list(approaches))].copy()
            s = f["approach_id"].map(factor).to_numpy(float)
            f["y"], f["abs_err"] = f["y"] * s, f["abs_err"] * s
            f["day"] = f["bin"].dt.tz_convert(TZ).dt.date
            out[k] = f
        sel_frames.append(out)
    days = np.array(sorted(set().union(*(set(f["day"]) for fr in sel_frames for f in fr.values()))))
    didx = pd.Index(days)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n).astype(float)
    one = np.ones((1, len(days)))
    rows = []
    for gname in groups:
        def mats(fr):
            ae, y, cnt = [], [], []
            for f in fr.values():
                m = np.ones(len(f), bool) if gname == "pooled" else (
                    f["is_long"].to_numpy(bool) if gname == "long" else ~f["is_long"].to_numpy(bool)
                    if gname == "short" else (f["group"] == gname).to_numpy())
                di = didx.get_indexer(f["day"])[m]
                ae.append(np.bincount(di, f["abs_err"].to_numpy()[m], len(days)))
                y.append(np.bincount(di, f["y"].to_numpy()[m], len(days)))
                cnt.append(np.bincount(di, minlength=len(days)).astype(float))
            return np.stack(ae, 1), np.stack(y, 1), np.stack(cnt, 1)

        def metrics(M, w):
            ae, y, cnt = M
            return ((w @ ae) / (w @ y)).mean(1), ((w @ ae) / (w @ cnt)).mean(1)
        Ma, Mb = mats(sel_frames[0]), mats(sel_frames[1])
        (wa, ma), (wb, mb) = metrics(Ma, one), metrics(Mb, one)
        (bwa, bma), (bwb, bmb) = metrics(Ma, W), metrics(Mb, W)
        dw, dm = bwa - bwb, bma - bmb
        rows.append({"group": gname, "WAPE_a": wa[0], "WAPE_b": wb[0], "WAPE_diff": wa[0] - wb[0],
                     "WAPE_ci_lo": np.percentile(dw, 2.5), "WAPE_ci_hi": np.percentile(dw, 97.5),
                     "MAE_a": ma[0], "MAE_b": mb[0], "MAE_diff": ma[0] - mb[0],
                     "MAE_ci_lo": np.percentile(dm, 2.5), "MAE_ci_hi": np.percentile(dm, 97.5),
                     "n_days": len(days)})
    return pd.DataFrame(rows)
