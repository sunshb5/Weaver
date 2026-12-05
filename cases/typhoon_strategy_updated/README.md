# Updated typhoon inference strategies

This directory contains the configurations and runners for the updated
0--240 h typhoon inference experiments. The setup supports ten cases and eight
selectable curves per case: Weaver's original three-schedule result, two
additional Weaver temporal strategies, Stormer, AFNO, Pangu-Weather, GraphCast,
and ARROW-MoE.

All tracks are saved at 6 h output cadence and use the same input fields,
tracker, and IBTrACS verification protocol. The rollout strategy is model
specific:

- Weaver, Stormer, and ARROW-MoE: three-schedule ensemble using 6/12/24 h.
- Additional Weaver curves: 24/12/6 hierarchy and divisible-interval ensemble.
- Pangu-Weather: native greedy composition using 24 h calls plus 6 h
  remainder calls.
- AFNO and GraphCast: fixed 6 h iterative rollout.

Each run writes `results/<case>/`, including `forecasts/*.npz`,
`interactive_dashboard.html`, track CSVs, and static figures. These generated
artifacts are excluded from Git. `cases/` contains the exact case
configurations used to generate them.
Checkpoint paths and strategy details are recorded in
`strategy_manifest.yaml`; the checkpoints themselves remain in their original
model directories and are not duplicated here.

The ten case configurations produce 80 forecast archives. Generated outputs
remain in the local experiment workspace.
