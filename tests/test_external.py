"""External validation (chunk 12): the dataset switch and the PEMS08 adapter.

The adapter tests need data/external/pems08/ (public, gitignored) and are skipped without it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "external" / "pems08" / "PEMS08_series.parquet"
needs_pems = pytest.mark.skipif(not RAW.exists(), reason="PEMS08 not downloaded")


def test_default_dataset_is_the_pilot_and_its_paths_are_unchanged():
    from src import dataset as DS
    from src import evaluate as E
    from src import splits as S
    assert DS.NAME == "pilot"
    assert S.SPLIT_DIR == REPO / "data" / "splits" / "pilot"
    assert E.RUNS_DIR == REPO / "results" / "runs"
    assert E.LEADERBOARD == REPO / "results" / "tables" / "leaderboard.csv"
    assert S.periods()["test"][0] == pd.Timestamp("2026-10-18", tz="Asia/Karachi")


def _in_pems(code: str) -> str:
    env = {**os.environ, "DL4STG_DATASET": "pems08"}
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True,
                          check=True).stdout


def test_pems08_switch_moves_every_output_away_from_the_pilot():
    out = json.loads(_in_pems(
        "import json, sys; sys.path.insert(0, '.')\n"
        "from src import splits as S, evaluate as E\n"
        "p = S.periods()\n"
        "print(json.dumps({'runs': str(E.RUNS_DIR), 'lb': str(E.LEADERBOARD), 'splits': str(S.SPLIT_DIR),"
        " 'p': {k: [str(a.date()), str(b.date())] for k, (a, b) in p.items()}}))"))
    assert "results/external/pems08" in out["runs"] and "results/external/pems08" in out["lb"]
    assert out["splits"].endswith("data/splits/pems08")
    p = out["p"]
    assert p["train"] == ["2016-07-01", "2016-08-05"] and p["test"] == ["2016-08-12", "2016-09-01"]
    assert p["val2"] == ["2016-07-29", "2016-08-05"] and p["val"] == ["2016-08-05", "2016-08-12"]
    assert p["train_tune"][1] == p["val2"][0]


def test_kernel_transition_matrices_are_row_normalised_and_directed():
    from src.models.gwnet import kernel_transition_matrices
    adj = pd.DataFrame({"from_approach": ["a", "a", "b"], "to_approach": ["b", "c", "c"], "weight": [0.5, 0.25, 1.0]})
    fwd, bwd = kernel_transition_matrices({"adjacency": adj}, ["a", "b", "c"])
    assert np.allclose(fwd[0], [0, 2 / 3, 1 / 3]) and np.allclose(fwd[1], [0, 0, 1]) and not fwd[2].any()
    assert np.allclose(bwd[2], [0.2, 0.8, 0]) and not bwd[0].any()


@needs_pems
def test_pems08_subset_is_deterministic_connected_and_in_the_pilot_schema():
    from src.data import external as X
    nodes = X.subset_nodes()
    assert nodes == X.subset_nodes() and len(set(nodes)) == 50 and nodes[0] == 13
    e = X.edges()
    und = {frozenset(p) for p in zip(e["from_id"], e["to_id"]) if set(p) <= set(nodes)}
    seen, todo = set(), [nodes[0]]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += [m for p in und if n in p for m in p if m != n]
    assert seen == set(nodes)
    d = X.load_pems08()
    c = d["counts_15min"]
    assert len(c) == 50 * 62 * 52 and c["observed"].all() and not c[["dark", "low_light"]].any().any()
    raw = X.raw_flow()
    k = nodes.index(13)
    first = c[c["approach_id"] == "013-S"].sort_values("bin")["count"].iloc[0]
    assert first == raw[72:75, 13].sum()                       # 06:00-06:15 of 1 Jul = steps 72-74
    assert c["bin"].dt.hour.between(6, 18).all() and k == 0
    a = d["adjacency"]
    assert (a["weight"] >= 0.1).all() and (a["weight"] <= 1).all() and set(a["from_approach"]) <= set(c["approach_id"])
