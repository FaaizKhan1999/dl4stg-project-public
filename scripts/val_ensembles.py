"""Validation error of learned models' seed ensembles (for the final model choice).

    python scripts/val_ensembles.py --task C --models tcn_corr@wape mlp_corr@wape ...

A learned run records its pooled validation error per training seed (summed over the seeds);
its *_ens run (the seeds' averaged prediction) has no validation score of its own. This script
retrains each model on train_tune with its selected setting and epoch count (one model per
training seed, as in tuning), checks that the per-seed validation error reproduces the one its
run recorded, and scores the seed-averaged prediction on val1 + val2 by the pooled-validation
rule (Task A: all 3 mask seeds; Task B: all folds, normalised counts; Task C: all horizons).
Writes results/tables/val_ensembles_task<T>.csv (one row per model; columns
val_per_seed = recorded total / number of training seeds, val_ensemble, their ratio).
Nothing from the test period is used.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402
from src.evaluate import find_run  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.select import Runner  # noqa: E402
from src.models.train import train  # noqa: E402

TAB = REPO_ROOT / "results" / "tables"


def n_seeds(task: str, cfg: dict) -> int:
    """Number of models whose errors the recorded validation total sums (select.Runner.val_error)."""
    if cfg.get("train_seeds"):
        return len(cfg["train_seeds"])
    return len(cfg.get("seeds") or [0]) if task == "C" else 1


def ensemble_val(d, task: str, name: str, log=print) -> dict:
    run = find_run(f"model_{task}_{name}")
    cfg = json.loads((run / "config.json").read_text())
    t0 = time.time()
    R = Runner(d, task, seeds=cfg.get("seeds"), train_seeds=cfg.get("train_seeds"))
    hp = dict(cfg["hyperparameters"])
    if cfg.get("label") == "insample" and "crossfit" not in hp:
        hp["crossfit"] = False      # chunk 8b correction runs: in-sample ridge forecasts (before cross-fitting)
    models = R.replicas(registry.get(cfg["model"], task), hp, "train_tune")
    train(models, epochs=cfg["epochs"], log=None)
    err, _ = R.val_error(models)
    e = y = 0.0
    for w in S.VAL_WINDOWS:
        p = R.predict(models, w) if task == "C" else R.mean_prediction(models, w)
        a, b = R.pooled(p, w)
        e, y = e + a, y + b
    n = n_seeds(task, cfg)
    r = {"model": name, "run": run.name, "n_seeds": n, "epochs": cfg["epochs"],
         "val_recorded_total": cfg["val_pooled_abs_error"], "val_reproduced_total": err,
         "reproduced": abs(err / cfg["val_pooled_abs_error"] - 1) < 1e-6,
         "val_per_seed": cfg["val_pooled_abs_error"] / n, "val_ensemble": e, "val_WAPE_ensemble": e / y,
         "ensemble_gain": e / (cfg["val_pooled_abs_error"] / n) - 1, "seconds": round(time.time() - t0, 1)}
    log(f"{name}: per seed {r['val_per_seed']:.1f}, ensemble {e:.1f} ({r['ensemble_gain']:+.2%}); "
        f"reproduced {r['reproduced']} ({r['seconds']}s)")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["A", "B", "C"])
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    d = load_pilot()
    rows = [ensemble_val(d, args.task, m) for m in args.models]
    out = TAB / f"val_ensembles_task{args.task}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
