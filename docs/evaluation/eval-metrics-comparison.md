# Evaluation protocol and baseline comparison

This note defines the common evaluation protocol used for WEAVER and the
retrained baselines.

## Data and split

| Item | Setting |
|---|---|
| Dataset | ERA5, 6-hourly |
| Grid | `128 x 256`, 1.40625 degrees |
| Training | 2008--2016 |
| Validation | 2017 |
| Test | 2018 |
| Model input | 71 physical fields |
| Reported variables | 2m temperature, 10m u/v wind, MSLP, Z500, T850 |
| Test samples | 1404 for evaluation through 336 h |

Normalization, climatology, and the regional prior are computed from the
training period only.

## Forecast protocol

- The model predicts a normalized state increment for a 6, 12, or 24 hour
  base interval.
- Medium-range forecasts are generated autoregressively. Each predicted
  increment is converted to physical units, added to the current state, and
  the updated state is renormalized before the next step.
- At a requested lead time, forecasts from all admissible base intervals are
  averaged in physical space.
- The complete evaluation grid uses 12-hour intervals from 12 to 336 hours.
- The paper table reports a selected subset of variables and lead times from
  this grid.

## RMSE

RMSE is computed in physical units. For each sample, the squared error is
averaged over the latitude-longitude grid with latitude weights
`w(i) = cos(latitude_i) / mean(cos(latitude))`. The reported value is the mean
of the sample RMSEs.

## ACC

ACC is computed from anomalies relative to the training climatology. Anomalies
from the complete test set are pooled before the latitude-weighted correlation
is evaluated. This follows the WeatherBench-2 global-pooling convention and
avoids dependence on batch composition.

## Baselines

The scale search covers S/M/L/XL/XXL candidates where applicable. Each baseline
uses the validation-selected checkpoint from its search family:

| Paper baseline | Local family | Selected configuration |
|---|---|---|
| FourCastNet / AFNO | AFNO | XL fine-tuned |
| Pangu-Weather | Pangu | P4.5 |
| GraphCast | GraphCast | L |
| Stormer | Stormer | L |
| ARROW | ARROW MoE | L |
| VA-MoE | Channel MoE | L |
| WEAVER | WEAVER | L |

Parameter counts, scale definitions, and selected configuration paths are
provided in `SCALE_SEARCH.md` and `BASELINE_COMPUTE.md`. Result payloads remain
in the experiment workspace.

## Outputs

Each evaluation produces a local JSON file containing RMSE and ACC for every
variable and lead time. Result payloads are excluded from Git.
