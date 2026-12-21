"""Task A sanity check: how much do the day models use the visible counts of the day?

    python scripts/zeroing_check_task_a.py [--models unet_1x1@wape ... grin_movements@wape]

For each run (latest of <model>@<loss>), every training seed's saved weights predict the test
period for every frozen mask seed twice: with the real inputs, and with every input computed
from visible counts set to 0 (DayGapFill.zero_dev: the deviations, the hybrid / interpolation
fill planes and, for correction models, the hybrid fill the correction is added to; masks,
calendar, light and road features unchanged). The model then sees each day's missingness but no
counts. The real predictions are checked against the run's saved predictions. WAPE as in
report_task_a.py: mean over the 3 mask seeds of the per-training-seed mean, std over training
seeds. Writes results/tables/zeroing_check_taskA.csv.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run, score  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.select import Runner  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from report_task_a import GAPS, gap_metrics  # noqa: E402

RUNS = REPO_ROOT / "results" / "runs"
TAB = REPO_ROOT / "results" / "tables"
MODELS = ["unet_1x1@wape", "unet_3x3@wape", "unet2_corr_1x1@wape", "unet2_corr_3x3@wape",
          "unet3d_1@wape", "unet3d_3@wape", "grin_none@wape", "grin_movements@wape", "grin_corr@wape", "grin_none_corr@wape"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    R = Runner(d, "A")
    rows = []
    for name in args.models:
        try:
            run = find_run(f"model_A_{name}", RUNS)
        except FileNotFoundError:
            print(f"(no run for {name})")
            continue
        t0 = time.time()
        cls = registry.get(name.split("@")[0], "A")
        saved = pd.read_parquet(run / "predictions.parquet")
        res = {"real": [], "zeroed": []}
        for w in sorted((run / "weights").glob("seed*.pt")):
            m = cls.load(w)
            preds = {"real": [], "zeroed": []}
            for k in S.SEEDS:
                inp, F, r = R.ctx("test", k)
                for kind in preds:
                    m.zero_dev = kind == "zeroed"
                    preds[kind].append(m.predict(inp, F, r, seed=k))
            real = pd.concat(preds["real"], ignore_index=True)
            ref = saved[saved["train_seed"] == m.seed].merge(real, on=["seed", "approach_id", "bin"])
            assert len(ref) == len(real) and np.allclose(ref["y_hat_x"], ref["y_hat_y"], atol=1e-3), name
            for kind in preds:
                res[kind].append(gap_metrics(score(pd.concat(preds[kind], ignore_index=True), d, "A", "test")))
        for gap in GAPS:
            v = {k: [x[gap]["WAPE"] for x in res[k]] for k in res}
            rows.append({"name": name, "run": run.name, "gap": gap, "n_train_seeds": len(v["real"]),
                         "WAPE_real": np.mean(v["real"]), "WAPE_real_seed_std": np.std(v["real"]),
                         "WAPE_zeroed": np.mean(v["zeroed"]), "WAPE_zeroed_seed_std": np.std(v["zeroed"]),
                         "change": np.mean(v["zeroed"]) - np.mean(v["real"])})
        print(f"{name}: {time.time() - t0:.0f}s")
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "zeroing_check_taskA.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print("\nTest WAPE with real inputs vs every count-derived input zeroed (mean over mask seeds of the "
          "per-training-seed mean); change = zeroed - real")
    print(t.pivot(index="name", columns="gap", values=["WAPE_real", "WAPE_zeroed", "change"])
          .reindex([n for n in args.models if n in set(t["name"])]).round(4).to_string())


if __name__ == "__main__":
    main()
