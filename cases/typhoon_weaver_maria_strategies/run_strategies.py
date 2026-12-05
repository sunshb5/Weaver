#!/usr/bin/env python3
"""Generate four deterministic Weaver temporal-strategy archives for Maria."""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
CASE_CODE = HERE.parent / "typhoon_10day"
sys.path.insert(0, str(CASE_CODE))

from forecast_case import (  # noqa: E402
    CONSTANTS, load_yaml, ordered_statistics, read_h5_state, resolve_case_path,
    resolve_model_path, strict_load, tracking_archive,
)


CASE_PATH = HERE / "case.yaml"
MODEL_CONFIG = resolve_case_path("weaver_core/configs/weaver.yaml")
CHECKPOINT = resolve_case_path("weaver_core/checkpoints/weaver_weights.ckpt")
PROJECT = resolve_case_path("weaver_core")
INTERVALS = (6, 12, 24)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; submit through Slurm")
    case = load_yaml(CASE_PATH)
    cfg = load_yaml(MODEL_CONFIG)
    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)

    net_cfg = cfg["model"]["net"]
    init_args = dict(net_cfg["init_args"])
    for key in ("region_map_path", "region_prior_init_path"):
        if key in init_args:
            init_args[key] = str(resolve_model_path(PROJECT, init_args[key]))
    module_name, class_name = net_cfg["class_path"].rsplit(".", 1)
    net = getattr(importlib.import_module(module_name), class_name)(**init_args)
    strict_load(net, CHECKPOINT, prefixes=("model.net.", "net.", "model."))
    device = torch.device("cuda")
    net = net.to(device).eval()

    variables = list(cfg["data"]["variables"])
    stats = resolve_model_path(PROJECT, cfg["data"]["statistics_dir"])
    mean = torch.from_numpy(ordered_statistics(stats, variables, "normalize_mean.npz")).view(1, -1, 1, 1).to(device)
    std = torch.from_numpy(ordered_statistics(stats, variables, "normalize_std.npz")).view(1, -1, 1, 1).to(device)
    diff_std = {
        interval: torch.from_numpy(ordered_statistics(
            stats, variables, f"normalize_diff_std_{interval}.npz"
        )).view(1, -1, 1, 1).to(device)
        for interval in INTERVALS
    }
    constants = [i for i, name in enumerate(variables) if name in CONSTANTS]
    initial = torch.from_numpy(read_h5_state(
        resolve_case_path(case["storm"]["input_h5"]), variables
    )).unsqueeze(0).to(device)

    def advance(state, interval):
        interval_tensor = torch.full((1,), interval / 10.0, device=device)
        increment = net((state - mean) / std, variables, interval_tensor)
        if constants:
            increment[:, constants] = 0.0
        return state + increment.float() * diff_std[interval]

    leads = list(range(0, 241, 6))
    pure = {interval: {0: initial} for interval in INTERVALS}
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for interval in INTERVALS:
            for lead in range(interval, 241, interval):
                pure[interval][lead] = advance(pure[interval][lead - interval], interval)

        hierarchy12 = {}
        hierarchy24 = {}
        for lead in leads:
            anchor12 = lead - lead % 12
            state12 = pure[12][anchor12]
            if lead % 12:
                state12 = advance(state12, 6)
            hierarchy12[lead] = state12

            anchor24 = lead - lead % 24
            state24 = pure[24][anchor24]
            remainder = lead % 24
            if remainder >= 12:
                state24 = advance(state24, 12)
                remainder -= 12
            if remainder:
                state24 = advance(state24, 6)
            hierarchy24[lead] = state24

        strategies = {
            "fixed6": [pure[6][lead] for lead in leads],
            "greedy_longest": [hierarchy24[lead] for lead in leads],
            "divisible_ensemble": [
                torch.stack([pure[i][lead] for i in INTERVALS if lead % i == 0]).mean(0)
                for lead in leads
            ],
            "schedule_ensemble": [
                torch.stack([pure[6][lead], hierarchy12[lead], hierarchy24[lead]]).mean(0)
                for lead in leads
            ],
        }

    lat = np.load(stats / "lat.npy", allow_pickle=False)
    lon = np.load(stats / "lon.npy", allow_pickle=False)
    output = HERE / "forecasts"
    for strategy, states in strategies.items():
        physical = [state[0].detach().float().cpu().numpy() for state in states]
        tracking_archive(
            output / f"{strategy}.npz", physical, variables, lat, lon,
            {"model_id": strategy, "kind": "weaver", "strategy": strategy,
             "checkpoint": str(CHECKPOINT), "input_h5": case["storm"]["input_h5"],
             "lead_hours": leads, "available_intervals_hours": list(INTERVALS)},
        )
        print(f"wrote {output / f'{strategy}.npz'}")


if __name__ == "__main__":
    main()
