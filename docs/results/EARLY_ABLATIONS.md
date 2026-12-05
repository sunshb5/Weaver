# Early design ablations

These experiments use the early TSA/SoftKoppenMoE setups and complement the
main paper ablation. They are included for the design questions raised in the
reviews.

## Fixed latitude-band partition

The comparison uses a 16-layer SoftKoppenMoE setup and the same six variables
and six lead times.

| Initialization | 36-cell mean change vs band |
|---|---:|
| Latitude-band chain | baseline |
| Geographic adjacency | +0.33% |
| Climatology cosine | +0.08% |
| Raw cosine prior (`climv2`) | +0.03% |

At 240 hours, the 36-cell mean change relative to the latitude-band run is
`-0.50%` for adjacency, `-0.34%` for climatology cosine, and `-1.15%` for
`climv2`.

Configurations are in `../fixed_band/configs/`.

## Bridge structure and K

The bridge/K comparison uses the same TSA evaluation protocol.

| Variant | Variable stream | Bridge pooling | Mean RMSE | Mean ACC |
|---|---|---|---:|---:|
| Stormer baseline | none | none | 108.620 | 0.87135 |
| Dual-line TSA | `channel_k=9` | single query | 108.932 | 0.86999 |
| Variable-first | `channel_k=null` | four queries, `pool_k=4` | **107.124** | **0.87282** |

The variable-first bridge improves mean RMSE over the baseline by `1.38%` and
over dual-line TSA by `1.66%`. Across the 36 variable-lead cells, it has lower
RMSE than dual-line TSA in `36/36` cells and lower RMSE than the baseline in
`34/36` cells.

Configurations are in `../bridge/configs/`, and the source models are in
`../bridge/models/`.
