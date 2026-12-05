# WEAVER experiment configurations

This is an index of the configuration sets included with the release. It
covers the baseline scale search and the additional WEAVER design experiments.

## Evaluation protocol

| Artifact | Purpose |
|---|---|
| `evaluation/EVALUATION_PROTOCOL.md` | Test split, rollout, RMSE/ACC, and evaluation commands |
| `evaluation/eval-metrics-comparison.md` | Common protocol and baseline configuration summary |
| `results/README.md` | Curated response-facing result summaries |
| `results/PAPER_TABLE1.md` | Selected main-table results |

## Module and prior configurations

| Artifact | Purpose |
|---|---|
| `module_isolation/configs/` | A, B, and full WEAVER module-isolation settings |
| `retraining_controls/configs/` | Frozen-backbone and no-prior control settings |
| `fixed_band/configs/` | Fixed latitude-band and prior-initialization settings |
| `bridge/configs/` | TSA bridge and K settings |
| `bridge/models/` | TSA bridge source models |

## Compute summary

`BASELINE_COMPUTE.md` contains parameters, FLOPs, model-call latency, and the
training budget.

`results/ROUTING.md` contains the quantitative routing summary and figures.

## Tropical-cyclone case configurations

| Artifact | Purpose |
|---|---|
| `../cases/typhoon_10day/README.md` | Six-model tropical-cyclone case setup |
| `../cases/typhoon_10day/case.yaml` | Main case configuration |
| `../cases/typhoon_10day/case_native_policy.yaml` | Native-rollout policy configuration |
| `../cases/typhoon_multi_10day/storm_manifest.yaml` | Multi-case manifest |
| `../cases/typhoon_strategy_updated/README.md` | Ten-case, multi-strategy archive setup |
| `../cases/typhoon_weaver_maria_strategies/README.md` | WEAVER rollout/composition strategy setup |
| `../cases/typhoon_tracker_tuning_maria/README.md` | Tracker sensitivity setup |

Prediction archives, track CSVs, dashboards, and per-case result reports are
generated locally and excluded from the release tree.

## Optimization controls

The learning-rate control configurations are under
`optimization_controls/configs/`. Frozen-backbone and no-prior configurations
are under `retraining_controls/configs/`.
