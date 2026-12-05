# Response support material

This index maps each point in the author response to the corresponding code,
configuration, or protocol document.

## Scale search

The response states that search spaces, parameter counts, and FLOPs are public.
Model-call latency is summarized in the compute appendix.

| Artifact | Contents |
|---|---|
| `SCALE_SEARCH.md` | Search families, selected configurations, and scale definitions |
| `scale_search/configs/` | Architecture-scale scan configurations |
| `scale_search/selected/configs/` | Selected baseline configurations |

## Early design experiments

The response states that fixed latitude-band partitions, bridge structure, K,
and related design choices were examined in early experiments.

| Artifact | Contents |
|---|---|
| `results/PAPER_TABLE1.md` | Selected main-table results from the submitted paper |
| `ABLATIONS.md` | Configuration index for the design experiments |
| `results/MODULE_ABLATION.md` | Six-way CCA/MoE results at 120 hours |
| `results/EARLY_ABLATIONS.md` | Fixed-band, bridge-structure, and K results |
| `fixed_band/configs/` | Latitude-band and prior-initialization configurations |
| `bridge/configs/` | TSA bridge configurations |
| `bridge/models/` | Source models used by the bridge comparison |
| `module_isolation/configs/` | A/B/full WEAVER control configurations |

## Method description

The implementation mapping for the backbone and RP-MoE is in
`MODEL_OVERVIEW.md`, with source references in the release tree.

## Evaluation protocol

The dataset split, rollout, RMSE/ACC definitions, and evaluation commands are
in `evaluation/EVALUATION_PROTOCOL.md`.

## Model-call compute

The parameter, FLOPs, model-call latency, and training-budget summary for the
selected checkpoints is in `BASELINE_COMPUTE.md`.

## Additional experiments

The broader configuration index, including retraining controls, optimization
controls, and typhoon case configurations, is in `WEAVER_EXPERIMENTS.md`.
Quantitative routing results and visualizations are in `results/ROUTING.md`.
