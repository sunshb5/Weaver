# Multi-case typhoon evaluation

This directory contains the manifest and runner for the multi-case tropical
cyclone evaluation.

- `storm_manifest.yaml` defines the evaluated storms.
- `prepare_cases.py` creates per-storm case configurations.
- `run_case.slurm` runs the configured models.

Forecast tensors, track CSVs, figures, and per-case reports are generated under
`outputs/` and excluded from Git.
