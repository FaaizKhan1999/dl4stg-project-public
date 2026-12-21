"""Low-rank (Task A) selection under the pooled-validation rule, plus a rank sensitivity table.

    python scripts/sensitivity_lowrank.py

1. Selects (rank, ridge) over the full grid with the SAME rule as scripts/run_baselines.py
   (pooled absolute validation error over val1 + val2 and all seeds; ties -> simpler).
2. For ranks 1-5 at the selected ridge: validation WAPE per window and test WAPE.
   The test columns are a SENSITIVITY check only and are never used for selection.

Output: results/tables/sensitivity_lowrank.csv and results/tables/lowrank_selection.json.
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import run_baselines as RB  # noqa: E402
from src import splits as S  # noqa: E402
from src.baselines.gap_filling import LowRank  # noqa: E402
from src.data.load import load_pilot  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"


def main():
    d = load_pilot()
    R = RB.TaskA(d)
    hp, total, per, vals = RB.select(R, LowRank, RB.GRIDS["low_rank"], "A")
    sel = {"selected": hp, "pooled_abs_error": total, "val_wape_per_window": per,
           "grid": [{"hp": h, "pooled_abs_error": round(v, 1), "val_wape": p} for h, v, p in vals]}
    (TAB / "lowrank_selection.json").write_text(json.dumps(sel, indent=2))
    print("selected:", hp, per)
    rows = []
    for rank in range(1, 6):
        h = {"rank": rank, "ridge": hp["ridge"]}
        _, per_w = RB.tune_value(R, LowRank, h, "A")
        res = R.run(LowRank, h, "test")[1]
        e, y = RB.pooled_error("A", res)
        hl = res["headline"]
        rows.append({"rank": rank, "ridge": hp["ridge"], "selected": h == hp,
                     "val1_WAPE": per_w["val"], "val2_WAPE": per_w["val2"],
                     "test_WAPE_pooled_seeds (not used for selection)": round(e / y, 4),
                     "test_WAPE_short_seed0 (not used)": hl.get("WAPE_short"),
                     "test_WAPE_long_seed0 (not used)": hl.get("WAPE_long")})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(TAB / "sensitivity_lowrank.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
