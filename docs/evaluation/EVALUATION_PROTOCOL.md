# Evaluation protocol

This document defines the data split, rollout, metrics, and evaluation command
used by `evaluate.py`.

## Data

| Item | Setting |
|---|---|
| Dataset | ERA5, 6-hourly |
| Grid | `128 x 256`, 1.40625 degrees |
| Training | 2008--2016 |
| Validation | 2017 |
| Test | 2018 |
| Model input | 71 physical fields |

Normalization, climatology, and the regional prior are computed from the
training period only.

The evaluation set contains 1404 samples when the maximum lead is 336 hours.
The last 56 source files are omitted because their maximum-lead target is not
available.

## Forecast rollout

The model supports base intervals of 6, 12, and 24 hours. For a target lead
time, every admissible base interval performs an autoregressive rollout:

1. Predict a normalized state increment.
2. Convert the increment to physical units and add it to the current state.
3. Renormalize the updated state.
4. Average forecasts from all admissible base intervals in physical space.

The full evaluation grid runs from 12 to 336 hours at 12-hour intervals. The
paper table reports a selected subset of variables and lead times from this
grid.

## Metrics

RMSE is computed in physical units. For each sample, the latitude-weighted
spatial mean squared error is evaluated and the reported RMSE is averaged over
test samples.

ACC is computed from anomalies relative to the training climatology. Anomalies
from the complete test set are pooled before the latitude-weighted correlation
is evaluated, following the WeatherBench-2 global-pooling convention.

Loading must report `Missing keys = 0` before the evaluation result is used.

## Model configurations

| Variant | Configuration |
|---|---|
| Paper model | `configs/weaver.yaml` |

The evaluation checkpoint is the released `weaver_weights.ckpt`.

## Command

Run evaluation on a compute node through:

```bash
sbatch --export="ALL,DATA_ROOT=/data/weaver_h5,OUTPUT=$PWD/outputs/test_metrics.json,LEAD_TIMES=24 72 120 240" jobs/evaluate.slurm
```

`evaluate.py` writes a local JSON file with RMSE and ACC for each variable and
lead time. Generated metrics are excluded from Git.
