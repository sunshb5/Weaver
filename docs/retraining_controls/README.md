# Retraining controls

This directory contains configurations for the frozen-backbone and
no-prior-control experiments:

- `a_frozen_phase1`: variable-first backbone with the regional-prior MoE
  trained on the frozen backbone.
- `b_frozen_noprior_phase1`: no-prior sparse-MoE control.
- `a_frozen_noprior_target72_120`: targeted no-prior optimization control.

Checkpoints, optimizer states, W&B files, test metrics, and monitor logs remain
in the original experiment workspace.

