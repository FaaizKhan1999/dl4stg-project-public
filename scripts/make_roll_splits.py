"""Masks and forecast origins for the rolling-origin robustness check (chunk 10).

    python scripts/make_roll_splits.py

Writes data/splits/pilot/gap_masks_val_roll2_seed{0,1,2}.parquet and
forecast_origins_val_roll2.parquet (27 Sep - 3 Oct: the epoch-choice week of rolling window 2),
built with exactly the rules and seeds of the main splits (src.splits.gap_masks /
forecast_origins), plus MANIFEST_roll.json (row counts, SHA-256, git commit). The main split
files and MANIFEST.json are not touched. The test windows of the rolling check reuse the frozen
val (11 - 17 Oct) and val2 (4 - 10 Oct) masks and origins, built with the same rules.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import git_commit  # noqa: E402

SPLITS = ("val_roll2",)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    d = load_pilot()
    out = S.SPLIT_DIR
    rows, hashes = {}, {}
    for split in SPLITS:
        for seed in S.SEEDS:
            m = S.gap_masks(d, split, seed)
            p = out / f"gap_masks_{split}_seed{seed}.parquet"
            m.to_parquet(p, index=False)
            rows[p.stem] = {"bins": len(m), "blocks": int(m["block_id"].nunique()),
                            "bins_short": int((~m["is_long"]).sum()), "bins_long": int(m["is_long"].sum())}
            hashes[p.name] = sha256(p)
        o = S.forecast_origins(d, split)
        p = out / f"forecast_origins_{split}.parquet"
        o.to_parquet(p, index=False)
        rows[p.stem] = {f"h{h}": {"all": int((o["horizon"] == h).sum()),
                                  "main": int(((o["horizon"] == h) & o["main"]).sum())} for h in S.HORIZONS}
        hashes[p.name] = sha256(p)
    man = {"periods": {k: [S.periods()[k][0].isoformat(), S.periods()[k][1].isoformat()]
                       for k in ("train_tune", "val2", "val", "train_roll2", "val_roll2")},
           "windows": {"roll1": {"fit": "train_tune", "epoch_choice": "val2", "test": "val"},
                       "roll2": {"fit": "train_roll2", "epoch_choice": "val_roll2", "test": "val2"},
                       "main": {"fit": "train", "epoch_choice": "val + val2 (fit train_tune)", "test": "test"}},
           "note": "robustness check only: the rolling test windows are the main validation windows",
           "rows": rows, "sha256": hashes, "git_commit": git_commit()}
    (out / "MANIFEST_roll.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
