"""Build the frozen evaluation splits for the pilot and write them to data/splits/pilot/.

    python scripts/make_splits.py

Files hold only IDs and timestamps (no counts), so they are committed.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import splits as S  # noqa: E402
from src.data.load import PILOT_DIR, load_pilot  # noqa: E402
from src.evaluate import git_commit  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    d = load_pilot()
    out = S.SPLIT_DIR
    out.mkdir(parents=True, exist_ok=True)
    rows = {}

    targets = S.target_approaches(d)
    (out / "targets.json").write_text(json.dumps(
        {"targets": targets, "late_starters_inputs_only": list(S.LATE_STARTERS),
         "new_camera_task_b": S.NEW_CAMERA}, indent=2))
    rows["targets"] = len(targets)

    folds = S.site_folds(d)
    (out / "folds.json").write_text(json.dumps({"folds": [f.to_dict() for f in folds]}, indent=2))
    rows["folds"] = len(folds)

    for split in ("val", "val2", "test"):
        for seed in S.SEEDS:
            m = S.gap_masks(d, split, seed)
            m.to_parquet(out / f"gap_masks_{split}_seed{seed}.parquet", index=False)
            rows[f"gap_masks_{split}_seed{seed}"] = {
                "bins": len(m), "blocks": int(m["block_id"].nunique()),
                "bins_short": int((~m["is_long"]).sum()), "bins_long": int(m["is_long"].sum())}
        o = S.forecast_origins(d, split)
        o.to_parquet(out / f"forecast_origins_{split}.parquet", index=False)
        rows[f"forecast_origins_{split}"] = {
            f"h{h}": {"all": int((o["horizon"] == h).sum()),
                      "main": int(((o["horizon"] == h) & o["main"]).sum())} for h in S.HORIZONS}

    nb = S.neighbours(d)
    (out / "neighbours.json").write_text(json.dumps(nb, indent=2))
    rows["neighbours_approaches_with_any"] = sum(1 for v in nb.values() if v)

    manifest = {
        "periods": {k: [v[0].isoformat(), v[1].isoformat()] for k, v in S.periods().items()},
        "periods_note": ("half-open [start, end), PKT. train/val/test are disjoint; val2 lies "
                         "inside train and is used only for tuning, with models fitted on train_tune"),
        "parameters": {
            "hide_fraction": S.HIDE_FRACTION, "hide_max_fraction": S.HIDE_MAX_FRACTION,
            "long_block_min": S.LONG_BLOCK_MIN, "window_bins": S.WINDOW,
            "horizons_bins": list(S.HORIZONS), "neighbour_min_share": S.NEIGHBOUR_MIN_SHARE,
            "late_starters": list(S.LATE_STARTERS), "new_camera": S.NEW_CAMERA,
            "joint_sites": [list(j) for j in S.JOINT_SITES],
            "block_lengths_from": "outage runs in data/interim/pilot/gap_lengths.parquet",
        },
        "seeds": list(S.SEEDS),
        "rows": rows,
        "git_commit": git_commit(),
        "data_hashes_sha256": {
            "data/pilot/final/counts_15min.parquet": sha256(PILOT_DIR / "counts_15min.parquet"),
            "data/pilot/final/travel_times_15min.parquet": sha256(PILOT_DIR / "travel_times_15min.parquet"),
            "data/interim/pilot/gap_lengths.parquet": sha256(S.GAP_RUNS_PATH),
        },
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(rows, indent=2))
    print(f"wrote {out.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
