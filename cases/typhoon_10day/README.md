# 10-day tropical-cyclone track case

This directory contains the configuration, model runner, common tracker,
plotting/reporting code, IBTrACS download helper, and job file. Generated case
outputs are written under this directory and are excluded from Git. The formal
comparison set is WEAVER, Stormer, AFNO (FourCastNet), Pangu-Weather,
GraphCast, and ARROW-MoE.

The AFNO, Pangu, and GraphCast entries use the workspace's local implementations
and checkpoints for those main-table model families. All models use the same
1.40625-degree physical input and fixed 6-hour rollout.

## Case design

The primary case is Typhoon Yutu (western North Pacific, 2018), initialized at
12 UTC on 23 October 2018 from `2018_1182.h5`. This is part of the common 2018
test period, retains a complete 10-day best-track window, and places its
Philippine landfall and pronounced turn in the 72--240 h diagnostic period.
The forecast lasts 240 h, with a position recorded every 6 h.

The protocol follows the tropical-cyclone case-study logic in Pangu-Weather:
use IBTrACS as the best-track reference, locate an MSLP local minimum, and
validate continuation with 850-hPa vorticity, 200--850-hPa thickness, and 10-m
wind. The exact paper radii are retained: 445 km for continuation and 278 km
for the diagnostic neighbourhood. The threshold values are also pinned in
`case.yaml`.

Every comparison is controlled as follows.

| Item | Fixed setting |
| --- | --- |
| Initial condition | The same physical ERA5 state: `stormer-main/data/h5/test/2018_1182.h5` |
| Forecast span and cadence | 0--240 h, one 6-h output per lead |
| Autoregression | One common 6-h iterative path (40 calls); no model-specific multi-interval ensemble |
| Centre tracker | The single implementation in `analyze_case.py`; identical 3×3 bounded sub-grid MSLP-basin fit after candidate acceptance |
| Reference and distance | IBTrACS v04r01 and great-circle direct-position error |
| Landfall | First ocean-to-land crossing on the common ERA5 land-sea mask |

Each model applies its own saved normalization at the model boundary, while the
underlying initial physical state is identical. The runner validates checkpoint
loading, variable lists, tracker fields, and model archives before forecasting.

All six curves use distinct colours: WEAVER, Stormer, AFNO, Pangu-Weather,
GraphCast, and ARROW-MoE. The path panel uses the common ERA5
land--sea mask for ocean/land shading and coastline contours. Following the
paper's local-MSLP-minimum concept, each accepted coarse-grid minimum is
localised with the same bounded 3×3 quadratic MSLP-basin fit for every model.
This resolves a centre within 0.6 grid spacing without changing candidate
selection or the paper's diagnostics; the selected original grid nodes remain
in `tracks.csv` as `grid_lat/grid_lon`. Markers show the resulting 6-hourly
sub-grid centres; the rounded connectors are display-only interpolation and
are never used for tracking or error calculation.
Natural Earth 1:110m public-domain boundary vectors are overlaid for readable
coastlines and country context; they do not enter any diagnostic.

## Run

Download the version-pinned IBTrACS source once, then submit the GPU job:

```bash
cd weaver_core/cases/typhoon_10day
bash download_ibtracs.sh
bash download_basemap.sh
sbatch run_case.slurm
```

`run_case.slurm` defaults to all six comparison models. A smoke run can select
models explicitly:

```bash
sbatch --export=ALL,MODEL_IDS="weaver stormer pangu" run_case.slurm
```

The job runs each model in a fresh Python process, which prevents different
experimental projects from contaminating each other through the shared
`stormer` module name. It runs only on a compute node.

## Outputs

After a complete run, `outputs/yutu_2018_main_table/` contains:

- `forecasts/<model>.npz`: compact 6-hourly fields required by the common
  tracker; it does not duplicate full 71-channel forecast tensors.
- `track_comparison.png`: 0--240 h paths, with all models retained.
- `position_error.png`: 6-hourly IBTrACS direct-position-error curves.
- `tracks.csv`: every refined tracked centre, its accepted raw-grid candidate,
  diagnostic status, and error.
- `REPORT.md`: the requested 72/120/168/240 h error table plus automated
  72--240 h turning, landfall, and path-error analysis.

A `terminated` trace means that no candidate passed the pre-registered common
tracker diagnostics.
