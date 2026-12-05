# Supplementary material

This directory documents the model configuration, baseline scale search,
evaluation protocol, ablation configurations, and summarized compute
measurements.

The repository does not include checkpoints, prediction tensors, per-run metric
files, or case-study output archives. Those artifacts remain in the experiment
workspace and are regenerated with the released code and configurations.

## Evidence guide

| Question | First file to open |
|---|---|
| What is the backbone and how is RP-MoE constructed? | `MODEL_OVERVIEW.md` |
| What data split, rollout, and metric protocol are used? | `evaluation/EVALUATION_PROTOCOL.md` |
| What scales and configurations were compared? | `SCALE_SEARCH.md` |
| What ablation configurations accompany the paper? | `ABLATIONS.md` |
| What result tables support the response? | `results/README.md` |
| What compute measurements are summarized? | `BASELINE_COMPUTE.md` |
| What other configuration sets are included? | `WEAVER_EXPERIMENTS.md` |

## Directory guide

| File or directory | Contents |
|---|---|
| `SCALE_SEARCH.md` | Baseline scale definitions and selected configurations |
| `scale_search/configs/` | Architecture-scale scan configurations |
| `scale_search/selected/configs/` | Selected baseline configurations |
| `ABLATIONS.md` | Fixed-band, K, bridge, module-isolation, and control configurations |
| `results/` | Curated result tables and routing figures |
| `fixed_band/configs/` | Region-prior initialization configurations |
| `bridge/configs/` | TSA bridge comparison configurations |
| `module_isolation/configs/` | A/B/full WEAVER module-isolation configurations |
| `retraining_controls/configs/` | Frozen-backbone and no-prior configurations |
| `optimization_controls/configs/` | Learning-rate control configurations |
| `BASELINE_COMPUTE.md` | Parameters, FLOPs, training budget, and latency |
| `../cases/` | Tropical-cyclone inference code and case configurations |

Archived YAML snapshots retain their original experiment structure. Absolute
paths were replaced with `${WORKSPACE}` where required. Set `WORKSPACE` to the
root containing the copied experiment directories before reusing a snapshot.
