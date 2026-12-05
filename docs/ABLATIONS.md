# Ablation configurations

This note indexes the configuration sets used for the paper's design analysis
and the supporting early experiments. Per-run predictions and metric files
remain in the experiment workspace.

The corresponding result summaries are:

- `results/MODULE_ABLATION.md`
- `results/EARLY_ABLATIONS.md`

## Fixed latitude-band partition

The region-prior initialization comparison uses four configurations with the
same 16-layer SoftKoppenMoE setup:

| Run | Initialization | Configuration |
|---|---|---|
| band | latitude-band chain | `fixed_band/configs/abl_04_newmap.yaml` |
| adj | geographic adjacency | `fixed_band/configs/abl_04_binit_adj.yaml` |
| clim | climatology cosine | `fixed_band/configs/abl_04_binit_clim.yaml` |
| climv2 | raw cosine prior | `fixed_band/configs/abl_04_binit_climv2.yaml` |

## K and bridge structure

The early TSA comparison includes two variable-stream and bridge settings:

| Run | Variable stream | Bridge pooling | Configuration |
|---|---|---|---|
| dual-line TSA | latent aggregation with `channel_k=9` | single-query `ChannelPool` | `bridge/configs/pretrain_tsa.yaml` |
| variable-first | per-position `channel_k=null` | four-query `pool_k=4` | `bridge/configs/pretrain_tsa_var_first.yaml` |

The compared structures are:

```text
stormer-main baseline
dual-line TSA: spatial block -> bridge 1 -> variable block -> bridge 2
variable-first: variable block -> bridge 2 -> spatial block -> bridge 1
```

The implementation is in:

```text
bridge/models/stormer.py
bridge/models/stormer_var_first.py
```

## Module isolation

The module-isolation configurations are:

```text
module_isolation/configs/a_phase1.yaml
module_isolation/configs/b_phase1.yaml
module_isolation/configs/weaver_phase1.yaml
```

## Additional controls

The frozen-backbone, no-prior, and learning-rate control configurations are in:

```text
retraining_controls/configs/
optimization_controls/configs/
```
