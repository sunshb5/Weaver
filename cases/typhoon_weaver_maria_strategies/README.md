# WEAVER rollout strategy comparison

This case compares deterministic rollout and composition strategies for one
WEAVER checkpoint and one initial condition.

- `case.yaml` defines the case and strategy inputs.
- `run_strategies.py` runs the configured strategies.

The comparison uses one fixed initial state, a common 6-hour output cadence,
and the same tracker for every strategy. Forecast tensors, verification data,
tracks, figures, and result reports are generated locally and excluded from
Git.
