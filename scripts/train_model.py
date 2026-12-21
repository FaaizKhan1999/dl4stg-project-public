"""Train a learned model: tuning, final refit, test prediction, save_run, leaderboard.

    python scripts/train_model.py --model mlp --task A B C [--config configs/models/mlp.yaml] [--select]

--select: grid search over the config's `grid` (fits on train_tune; early stopping and the choice
          by the pooled validation error over val1 + val2 and all seeds / folds).
otherwise: the config's `default` settings; the epoch count is still found by early stopping
          on val1 + val2. Never on test.
Then: refit on train (6 Sep - 10 Oct) for the selected number of epochs, predict the test
period once, score, save_run("model_<task>_<name>") with the weights, rebuild the leaderboard.
Commit the code first so the run records a clean commit.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from src import dataset as DS  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import (check_leaderboard, mean_over_seeds, rebuild_leaderboard,  # noqa: E402
                          save_run, score)
from src.models import registry  # noqa: E402
from src.models.compare import print_compare  # noqa: E402
from src.models.select import Runner, final_fit, select  # noqa: E402


def shapes(m) -> dict:
    """Tensor shapes of a prepared model's training data."""
    d = m.data
    if m.task == "C":
        return {"window [cases, W, N, C]": [len(d), *d.dev.shape[1:], d.feat.shape[2]],
                "lags [cases, H, 2]": list(d.lag.shape), "targets [cases, H]": list(d.y.shape)}
    return {"x [T, N, C]": list(d.nt.x.shape), "training samples": int(len(d.pairs)),
            "sample": "(day, approach)" if m.task == "A" else "(bin, approach)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=registry.names())
    ap.add_argument("--task", nargs="+", required=True, choices=["A", "B", "C"])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="no per-epoch log")
    args = ap.parse_args()
    cfg_path = (args.config or REPO_ROOT / "configs" / "models" / f"{args.model}.yaml").resolve()  # relative ok
    cfg = yaml.safe_load(cfg_path.read_text())
    log = None if args.quiet else print
    warnings.simplefilter("ignore")
    t_all = time.time()
    d = DS.load()   # the pilot unless DL4STG_DATASET says otherwise
    times = {}
    for task in args.task:
        t0 = time.time()
        cls = registry.get(args.model, task)
        tc = cfg["tasks"][task]
        R = Runner(d, task, seeds=cfg.get("seeds", {}).get(task),
                   train_seeds=cfg.get("train_seeds", {}).get(task))
        grid = tc["grid"] if args.select else [tc["default"]]
        grid = [{**cfg.get("train", {}), **g} for g in grid]
        print(f"=== Task {task}: {cls.__name__}, {len(grid)} setting(s), seeds {R.seeds}")
        t1 = time.time()
        t_setup = t1 - t0
        sel = select(R, cls, grid, log=log)
        t_tune = time.time() - t1
        print(f"  chosen {sel['hp']} epochs={sel['epochs']} val WAPE {sel['val_wape_per_window']}")
        t1 = time.time()
        models, fin = final_fit(R, cls, sel["hp"], sel["epochs"], log=log)
        t_fit = time.time() - t1
        t1 = time.time()
        multi = (task == "C" and len(models) > 1) or bool(R.train_seeds)
        ens = None
        if multi:
            # headline = per-seed mean +- std; the seeds' averaged prediction is a separate run
            groups = R.by_seed(models)            # Task B: the folds of one training seed together
            per_pred = [R.predict(g, "test") if task in ("A", "B") else R.predict(g, "test").assign(seed=g[0].seed)
                        for g in groups]
            per = [score(p, d, task, "test") for p in per_pred]
            res = mean_over_seeds(per, [g[0].seed for g in groups])
            pred = pd.concat(per_pred, ignore_index=True)
            ens_pred = R.mean_prediction(models, "test")
            ens = (ens_pred, score(ens_pred, d, task, "test"))
            seed_stats = {"per_seed": {g[0].seed: p["headline"] for g, p in zip(groups, per)}}
        else:
            pred = R.predict(models, "test")
            res = score(pred, d, task, "test")
            seed_stats = None
        t_pred = time.time() - t1
        config = {
            "task": task, "model": args.model, "class": cls.__name__, "config_file": str(cfg_path.relative_to(REPO_ROOT)),
            "hyperparameters": sel["hp"], "epochs": sel["epochs"], "seeds": R.seeds,
            **({"train_seeds": R.train_seeds} if R.train_seeds else {}),
            "replicas": [{"key": m.key, "seed": m.seed} for m in models],
            "selection": "pooled validation error (sum of |e| over val1+val2, all seeds/folds/horizons; "
                         "Task B on normalised counts); ties within 0.1% -> simplest; epochs by early stopping",
            "selected_by_grid": args.select,
            "val_pooled_abs_error": sel["val_pooled_abs_error"], "val_wape_per_window": sel["val_wape_per_window"],
            "trials": [{k: t[k] for k in ("hp", "epochs", "val_pooled_abs_error", "val_wape_per_window",
                                          "stopped_early", "seconds")} for t in sel["trials"]],
            "tuning_history": sel["history"], "final_history": fin["history"],
            "fit_period": "train", "tuned_on": "val1 (11-17 Oct) + val2 (4-10 Oct), fit on train_tune",
            "tensor_shapes": shapes(models[0]),
            "prediction": ("one per training seed (column train_seed; seed = frozen mask seed); headline = "
                           "per-training-seed mean +- std; training-seed-averaged prediction in run "
                           f"model_{task}_{args.model}_ens" if task == "A" and multi else
                           "one model per fold and training seed (column train_seed); headline = "
                           "per-training-seed mean +- std; training-seed-averaged prediction in run "
                           f"model_{task}_{args.model}_ens" if task == "B" and multi else
                           "one per training seed (column seed); headline = per-seed mean +- std; "
                           f"seed-averaged prediction in run model_{task}_{args.model}_ens"
                           if multi else "per seed (A) / fold (B)"),
            "headline": "per-seed mean +- std (*_seed_std)" if multi else "as scored",
            "seed_stats_test": seed_stats,
            "seconds": {"setup": round(t_setup, 1), "tuning": round(t_tune, 1),
                        "final_fit": round(t_fit, 1), "predict_and_score": round(t_pred, 1)},
        }
        run = save_run(f"model_{task}_{args.model}", pred, res, config)
        if ens:
            save_run(f"model_{task}_{args.model}_ens", ens[0], ens[1],
                     {**config, "ensemble": True, "members": R.seeds, "base_run": run.name,
                      "prediction": "mean of the seeds' predictions", "headline": "as scored"})
        for m in models:
            m.save(run / "weights" / (f"fold{m.key}" + (f"_seed{m.seed}" if R.train_seeds else "") + ".pt"
                                      if task == "B" else f"seed{m.key}.pt"))
        times[task] = round(time.time() - t0, 1)
        h = res["headline"]
        print(f"  test {json.dumps({k: v for k, v in h.items() if k != 'n_bins'})}")
        if ens:
            print(f"  ensemble (_ens) {json.dumps({k: v for k, v in ens[1]['headline'].items() if k != 'n_bins'})}")
        print(f"  shapes {config['tensor_shapes']}")
        print_compare(task, {f"{args.model} (this run)": res},
                      also=["pooled_ridge_ar", "ha_decay"] if task == "C" else ())
        print(f"  {run.name}: {times[task]:.1f}s (tuning {t_tune:.1f}s, final fit {t_fit:.1f}s)")
    lb = rebuild_leaderboard()
    print(f"leaderboard rebuilt: {len(lb)} rows; problems: {check_leaderboard(lb) or 'none'}")
    print(f"times per task (s): {times}; total {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
