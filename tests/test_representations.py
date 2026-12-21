"""Tests of the graph and grid builders."""
import copy

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src import splits as S
from src.data.load import PILOT_DIR, load_pilot
from src.graph.build import build_graph
from src.grid.build import build_grid, heading_channel

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")


@pytest.fixture(scope="module")
def d():
    return load_pilot()


def test_approach_graph_uses_training_period_only(d):
    G0, A0, n0 = build_graph(d, "train", "approach")
    d2 = copy.copy(d)
    tt = d["travel_times_15min"].copy()
    out = ~S.in_period(tt["bin"], "train")
    tt.loc[out, "vehicles"] = tt.loc[out, "vehicles"] * 50 + 7
    tt.loc[out, "median_s"] = tt.loc[out, "median_s"] * 3
    fake = tt[out].head(200).assign(to_approach="6808-NS")  # a new pair outside train
    d2["travel_times_15min"] = pd.concat([tt, fake], ignore_index=True)
    G1, A1, n1 = build_graph(d2, "train", "approach")
    assert n0 == n1
    np.testing.assert_array_equal(A0, A1)
    assert set(G0.edges) == set(G1.edges)
    for e in G0.edges:
        assert G0.edges[e] == G1.edges[e]


def test_approach_graph_edges(d):
    G, A, nodes = build_graph(d, "train", "approach")
    assert len(nodes) == 22 and A.shape == (22, 22)
    w = np.array([G.edges[e]["weight"] for e in G.edges])
    assert (w >= 0.05).all() and (w <= 1).all()
    assert not any(u == v for u, v in G.edges)
    assert all({"weight", "median_travel_s", "vehicles"} <= set(G.edges[e]) for e in G.edges)
    # tuning view: fewer training days, still a valid graph
    Gt, At, _ = build_graph(d, "train_tune", "approach")
    assert At.shape == (22, 22)


def test_road_graph(d):
    G, A, nodes = build_graph(d, kind="road")
    assert isinstance(G, nx.DiGraph) and A.shape == (len(nodes), len(nodes))
    att = [v for _, v in G.nodes(data="approaches") if v]
    assert sorted(x for v in att for x in v) == sorted(d["approaches"]["approach_id"])
    rs = d["road_segments"].set_index("seg_id")
    for u, v in list(G.edges)[:500]:
        assert rs.loc[u, "to_node"] == rs.loc[v, "from_node"]


def test_grid(d):
    g = build_grid(d, 500)
    assert len(g.cells) == g.H * g.W
    assert g.cells["occupied"].sum() == 9  # one cell per site
    assert list(heading_channel([0, 44, 45, 90, 180, 230, 270, 316])) == [0, 0, 1, 1, 2, 3, 3, 0]
    c = d["counts_15min"]
    X = c.pivot(index="approach_id", columns="bin", values="count")
    T, M = g.to_tensor(X.iloc[:, :52])
    assert T.shape == (52, 4, g.H, g.W) and M.shape == T.shape
    r, col, ch = g.index["4803-NS"]
    v = X.loc["4803-NS"].iloc[:52].to_numpy()
    ok = np.isfinite(v)
    np.testing.assert_allclose(T[ok, ch, r, col], v[ok], rtol=1e-5)
    assert not M[:, :, 0, 0].any()  # an empty corner cell is never observed
