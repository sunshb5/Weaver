# Routing analysis

The routing analysis combines regional-prior diagnostics from the trained
24-block WEAVER checkpoint with expert-preference maps from the matched MoE
comparison. The diagnostics use eight validation batches for the 6, 12, and
24-hour base intervals.

## Quantitative results

| Quantity | Range or mean |
|---|---:|
| Prior scale `exp(beta)` | 0.645--1.324 |
| Prior/data ratio | 0.239--0.651 |
| Top-3 expert set changed by prior | 34.7% of tokens |
| Top-1 expert changed by prior | 27.7% of tokens |
| Cosine similarity between learned and initial region prior | 0.813--0.998 |
| Mean pairwise cosine between region preference rows | -0.080 |

The first two rows show that the prior has a measurable effect while remaining
below the token-dependent routing term on average. The changed-set rates show
that removing the prior changes a substantial fraction of routed experts.

## Figures

### Prior strength and routing change by block

![Regional-prior diagnostics](figures/regional_prior_diagnostic.png)

### Expert preference across layers

![Expert preference across layers](figures/expert_preference_all_layers.png)

### Per-expert spatial preference

![Per-expert spatial preference](figures/per_expert_spatial_preference.png)

The three views use the same variable order and validation protocol and
together show the learned regional structure, block-level prior strength, and
the spatial specialization of individual experts.
