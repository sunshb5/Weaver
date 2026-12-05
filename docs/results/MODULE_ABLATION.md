# Module ablation at 120 hours

This table isolates cross-coupled attention and spatial transformation at a
fixed 120-hour lead time. PF-MoE is prior-free sparse MoE. RP-MoE adds the
regional prior.

Columns:

| ID | Spatial module | CCA |
|---|---|---|
| A | MLP | No |
| B | MLP | Yes |
| C | PF-MoE | No |
| D | RP-MoE | No |
| E | PF-MoE | Yes |
| F | RP-MoE | Yes |

## RMSE

Lower is better.

| Variable | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| T2m | 1.48 | 1.47 | 1.46 | 1.44 | 1.46 | **1.42** |
| U10 | 2.49 | 2.48 | 2.46 | 2.45 | 2.43 | **2.41** |
| MSLP | 345.02 | 339.23 | 336.05 | 333.56 | 330.76 | **326.24** |
| Z500 | 348.45 | 342.95 | 339.66 | 336.55 | 333.52 | **329.76** |
| T850 | 1.86 | 1.83 | 1.82 | 1.81 | 1.80 | **1.77** |

## ACC

Higher is better.

| Variable | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| T2m | 0.87 | 0.87 | 0.88 | 0.88 | 0.88 | **0.88** |
| U10 | 0.79 | 0.80 | 0.80 | 0.80 | **0.81** | **0.81** |
| MSLP | 0.89 | 0.90 | 0.90 | 0.90 | 0.90 | **0.91** |
| Z500 | 0.94 | 0.94 | 0.95 | 0.95 | 0.95 | **0.95** |
| T850 | 0.87 | 0.87 | 0.88 | 0.88 | **0.89** | **0.89** |

CCA has equal or lower RMSE for every variable and spatial module. RP-MoE also
improves over PF-MoE with and without CCA. The final CCA+RP-MoE model has the
lowest RMSE in all five reported variables.

The corresponding configuration families are indexed in `../ABLATIONS.md`.
