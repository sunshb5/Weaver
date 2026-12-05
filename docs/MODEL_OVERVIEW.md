# Backbone and RP-MoE construction

This note gives the implementation-level description needed to connect the
paper terms to the released code.

## Backbone

WEAVER uses a Stormer-style patch Transformer backbone:

1. Each of the 71 physical fields is embedded with its own Conv2D patch
   embedding (`patch_size = 2`).
2. A shared spatial Transformer stack uses AdaLN-Zero conditioning on the
   forecast interval.
3. The model predicts a state increment and reconstructs the next weather
   state by `x_next = x + delta`.
4. The released configuration uses 24 blocks and hidden width 1024.

The backbone mapping is:

```text
paper dual-stream initialization -> weaver.models.patch_embedding.DualStreamPatchEmbedding
paper CCA                        -> weaver.models.backbone.CrossCoupledAttentionBlock
paper variable-to-spatial bridge -> weaver.models.backbone.VariableToSpatialBridge
paper spatial-to-variable bridge -> weaver.models.weaver.Weaver.spatial_to_variable
paper RP-MoE                     -> weaver.models.backbone.RegionalPriorMoEBlock
                                  -> weaver.models.rp_moe.SoftRegionalPriorMoE
```

## RP-MoE construction

The region prior is constructed offline from the ERA5 training period
(2008--2016):

1. Compute the temporal mean of each atmospheric field at every grid point.
2. For every `2 x 2` patch, form a descriptor from the patch means and
   standard deviations of all fields.
3. Standardize each descriptor dimension over all patches.
4. Apply Ward agglomerative clustering with a four-neighbor spatial
   connectivity constraint. Longitude is periodic; latitude is not.
5. Keep the resulting nine-region map fixed during training.
6. Average the standardized descriptors inside each region and use the
   resulting region descriptors to initialize the region-to-expert prior.

At layer `i`, patch `p`, routed expert `m`, the router combines the
token-dependent score with the region prior:

```text
a_{p,m} = z_p^T w_m + exp(beta_i) R[r_p, m]
```

where `z_p` is the spatial token, `r_p` is the fixed region label of the
patch, `R` is the learned region-to-expert matrix, and `beta_i` is the learned
per-layer prior scale. Each token executes the top-3 routed experts plus one
shared expert.

The implementation and exact default hyperparameters are in
`configs/weaver.yaml`, `weaver/models/backbone.py`, and
`weaver/models/rp_moe.py`.

