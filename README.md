# Spatio-Temporal Imputation and Forecasting of Aggregate Traffic Counts in Lahore

**Team:** Faaiz Khan, Fasih Tariq, Mubeen Ahmed
**Course:** Deep Learning for Space, Time and Graphs, Lahore University of Management Sciences (LUMS)

This is the public code release of the project. It contains code, configurations and tests only:
no data, results, figures or report.

## Summary

We study 15-minute traffic counts from automatic number-plate recognition (ANPR) cameras on a
Multan Road pilot in Lahore. We look at three tasks:
- **Task A, gap filling:** estimate counts at an existing camera while it is down.
- **Task B, new sites:** estimate counts at a site whose data the model never sees.
- **Task C, forecasting:** predict counts 15, 30 and 60 minutes ahead.

The code builds an evaluation protocol with outage-shaped masks, whole-site holdout and
validation-only model selection. It includes strong classical baselines, learned grid and graph
models (U-Net, ConvLSTM, GRIN, IGNNK, Graph WaveNet, plus MLP, GRU and TCN without space) and
paired day-block bootstrap comparisons. The strongest learned models are trained on the
evaluation metric (WAPE) and predict a correction to a strong baseline.

## Data

**The ANPR data is private and is NOT included in this repository.** The detections come from a
camera network that is not public, and only aggregated counts were ever used.

The code expects the pilot tables as Parquet files in `data/pilot/final/`:

| table | used for |
|---|---|
| `approaches.parquet` | one row per approach (site × direction): ids, coordinates, heading, OSM road match, lane cameras, night class, eligibility |
| `counts_15min.parquet` | one row per approach × 15-minute bin: `count` (NaN when not observed), `observed`, `reason`, and quality flags (`dark`, `low_light`, `uncertain`, `suspect_low`, `low_volume`, ...) |
| `counts_by_type_15min.parquet` | the same counts split by vehicle type |
| `movements.parquet`, `travel_times_15min.parquet` | plate-matched hops between approaches (aggregated), for the approach graph |
| `road_segments.parquet` | OpenStreetMap road segments around the corridor |
| `vehicle_types.parquet` | vehicle type names |

The exact columns and dtypes the code reads are listed in `src/data/load.py` (`TABLES`,
`BOOL_COLS`, `load_pilot`) and in the modules that use each table. The frozen evaluation splits
(`data/splits/pilot/`) are built from these tables by `scripts/make_splits.py`. Tests that need
the data skip themselves when it is missing.

## External validation on PEMS08 (public data)

PEMS08 is a public loop-detector flow benchmark. The release we use is
`https://huggingface.co/datasets/Davidham3/pems-stsgcn`, files `PEMS08/PEMS08_series.parquet` and
`PEMS08/PEMS08_edges.parquet` (the `distance.csv` edge list). Place both files in
`data/external/pems08/`.

**Implementation check: our Graph WaveNet layers on the full PEMS08 benchmark.** This uses public
data only. The script downloads the files itself and runs on a GPU:

    python scripts/external_gwn_benchmark.py --epochs 100

**Our protocol on a 50-sensor PEMS08 subset.** Select the dataset with `DL4STG_DATASET=pems08`.

    DL4STG_DATASET=pems08 python scripts/make_external_splits.py
    DL4STG_DATASET=pems08 python scripts/external_pems08.py --baselines
    DL4STG_DATASET=pems08 python scripts/train_model.py --model tcn --task C --config configs/external/pems08/tcn.yaml

The configs for every PEMS08 run are in `configs/external/pems08/`; see the docstring of
`scripts/external_pems08.py` for the full sequence.

**Note:** the Task A masks on PEMS08 draw their block lengths from the Lahore pilot's outage
lengths (`src/splits.py`, `_outage_run_lengths`). So `make_external_splits.py` needs the private
pilot data. The benchmark script above does not.

## Repository layout

    src/
      data/         loading the pilot and PEMS08, features (calendar, daylight)
      baselines/    classical baselines for Tasks A, B and C
      graph/        approach graph and road graph
      grid/         500 m grid representation
      preprocessing/  (empty package, placeholder)
      models/       learned models, training loop, model selection, intervals
      viz/          figures and maps
      splits.py     frozen evaluation splits (periods, targets, folds, masks, forecast origins)
      evaluate.py   scorer, run saving, leaderboard, paired day-block bootstrap
      capture.py    capture-rate estimation (capture-recapture over plate-matched movements)
      dataset.py    dataset switch (DL4STG_DATASET=pilot | pems08)
    scripts/        command-line entry points (each script's docstring lists its options)
    configs/        model and PEMS08 configurations (YAML)
    tests/          pytest tests

## Main commands

    pip install -r requirements.txt
    pytest                                            # tests (data-dependent tests skip without data)

    python scripts/make_splits.py                     # frozen splits of the pilot
    python scripts/run_baselines.py                   # all classical baselines, tuned on validation
    python scripts/train_model.py --model tcn --task C --config configs/models/wape/tcn.yaml
    python scripts/compare_models.py                  # paired day-block bootstrap vs the baselines
    python scripts/final_models.py                    # final model per task, chosen on validation only
    python scripts/summary_tables.py                  # cross-task summary tables
    python scripts/reproduce_final.py --part C        # reproducibility check of the final models

Model selection uses the validation windows only and never the test period.
