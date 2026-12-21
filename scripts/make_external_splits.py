"""Frozen splits of the PEMS08 external-validation subset (chunk 12).

    DL4STG_DATASET=pems08 python scripts/make_external_splits.py

Writes data/splits/pems08/ (sensor ids, dates and bins only; public data):
  subset.json        the 50 sensors (subset rule in src/data/external.py), the start sensor, the
                     kernel's sigma and edges (and the shortest-path sensitivity kernel's size)
  periods.json       the dates of every period (days 1-35 train, 29-35 val2, 36-42 val1,
                     43-62 test; train_tune = days 1-28)
  targets.json       every subset sensor
  neighbours.json    sensors linked by a kernel edge in either direction (for the breakdowns)
  folds.json         empty (no Task B on PEMS08)
  forecast_origins_{val,val2,test}.parquet   the protocol's rule (src.splits.forecast_origins)
  gap_masks_{val,val2,test}_seed{0,1,2}.parquet  Task A: the protocol's generator
                     (src.splits.gap_masks), block lengths drawn from Lahore's outage runs
                     (data/interim/pilot/gap_lengths.parquet), about 10 % of each sensor's bins
  MANIFEST.json      row counts and SHA-256 of the raw files and of every written file
"""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
if os.environ.get("DL4STG_DATASET") != "pems08":
    sys.exit("run with DL4STG_DATASET=pems08")

from src import dataset as DS  # noqa: E402
from src import splits as S  # noqa: E402
from src.data import external as X  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out = DS.SPLIT_DIR
    out.mkdir(parents=True, exist_ok=True)
    d = DS.load()
    nodes = X.subset_nodes()
    adj = d["adjacency"]
    (out / "subset.json").write_text(json.dumps({
        "rule": "the 50 sensors nearest (shortest road distance over the undirected distance.csv graph) "
                "to the sensor with the most distinct neighbours (ties: lowest id)",
        "start_sensor": nodes[0], "sensors": nodes, "approach_ids": sorted(X.node_id(n) for n in nodes),
        "kernel": {"sigma_m": float(adj["sigma_m"].iloc[0]) if len(adj) else None, "threshold": X.KERNEL_THRESHOLD,
                   "edges_within_subset_kept": int(len(adj)),
                   "edges": adj[["from_approach", "to_approach", "distance_m", "weight"]].round(4).to_dict("records")},
        "kernel_paths (sensitivity)": {"sigma_m": float(d["adjacency_paths"]["sigma_m"].iloc[0]),
                                       "edges_kept": int(len(d["adjacency_paths"]))}}, indent=2))
    per = {k: [str(a.date()), str((b - S.BIN).date())] for k, (a, b) in S.periods().items()}
    (out / "periods.json").write_text(json.dumps({"inclusive_dates": per, "days": DS.PERIOD_DAYS}, indent=2))
    targets = S.target_approaches(d)
    (out / "targets.json").write_text(json.dumps({"targets": targets}, indent=2))
    nb = {a: set() for a in targets}
    for f, t in zip(adj["from_approach"], adj["to_approach"]):
        nb[f].add(t)
        nb[t].add(f)
    (out / "neighbours.json").write_text(json.dumps({k: sorted(v) for k, v in sorted(nb.items())}, indent=2))
    (out / "folds.json").write_text(json.dumps({"folds": []}))
    rows = {}
    for split in ("val", "val2", "test"):
        o = S.forecast_origins(d, split)
        o.to_parquet(out / f"forecast_origins_{split}.parquet", index=False)
        rows[f"forecast_origins_{split}"] = len(o)
        for seed in S.SEEDS:
            m = S.gap_masks(d, split, seed)
            m.to_parquet(out / f"gap_masks_{split}_seed{seed}.parquet", index=False)
            rows[f"gap_masks_{split}_seed{seed}"] = len(m)
    files = sorted(p.name for p in out.iterdir() if p.name != "MANIFEST.json")
    (out / "MANIFEST.json").write_text(json.dumps({
        "dataset": "PEMS08 subset (src/data/external.py)",
        "raw_sha256": {p.name: sha(p) for p in sorted(X.RAW.glob("PEMS08_*.parquet"))},
        "gap_lengths_sha256": sha(S.GAP_RUNS_PATH), "rows": rows,
        "files_sha256": {f: sha(out / f) for f in files}}, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
