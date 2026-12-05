#!/usr/bin/env python3
"""Create a 6-hourly archive using each model's available greedy time policy.

The fixed-6-hour experiment remains in ``forecast_case.py``.  This companion
runner follows Pangu-Weather's greedy idea: at every valid time it composes the
fewest available 24/12/6-hour model calls.  Intermediate 6-hour states branch
from the preceding 24-hour anchor rather than forcing the full path through a
6-hour recurrence.
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from forecast_case import (
    CASE_DIR, CONSTANTS, WEAVER_ROOT, load_yaml, ordered_statistics,
    read_h5_state, resolve_case_path, resolve_model_path, select_model,
    strict_load, tracking_archive,
)


def greedy_last_step(lead, intervals):
    """Last call in the descending greedy decomposition of ``lead`` hours."""

    remainder = int(lead)
    schedule = []
    for interval in sorted(intervals, reverse=True):
        while remainder >= interval:
            schedule.append(interval)
            remainder -= interval
    if remainder:
        raise ValueError(f"cannot compose {lead} h from intervals {intervals}")
    return schedule[-1] if schedule else 0


def run_weaver_native(model_spec, cfg, input_path, output_path, lead_hours, cadence, device):
    project_dir = resolve_case_path(model_spec["project_dir"]).resolve()
    config_path = resolve_case_path(model_spec["config"]).resolve()
    checkpoint_path = resolve_case_path(model_spec["checkpoint"]).resolve()
    policy = model_spec["native_policy"]
    intervals = sorted({int(value) for value in policy["intervals"]})
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    sys.path.insert(0, str(project_dir))
    os.chdir(project_dir)
    net_cfg = cfg["model"]["net"]
    init_args = dict(net_cfg["init_args"])
    for key in ("region_map_path", "region_prior_init_path"):
        if key in init_args:
            init_args[key] = str(resolve_model_path(project_dir, init_args[key]))
    module_name, class_name = net_cfg["class_path"].rsplit(".", 1)
    net = getattr(importlib.import_module(module_name), class_name)(**init_args)
    strict_load(net, checkpoint_path, prefixes=("model.net.", "net.", "model."))
    net = net.to(device).eval()
    variables = list(cfg["data"]["variables"])
    statistics_dir = resolve_model_path(project_dir, cfg["data"]["statistics_dir"])
    mean = torch.from_numpy(ordered_statistics(statistics_dir, variables, "normalize_mean.npz")).view(1, -1, 1, 1).to(device)
    std = torch.from_numpy(ordered_statistics(statistics_dir, variables, "normalize_std.npz")).view(1, -1, 1, 1).to(device)
    diff_std = {
        interval: torch.from_numpy(ordered_statistics(statistics_dir, variables, f"normalize_diff_std_{interval}.npz")).view(1, -1, 1, 1).to(device)
        for interval in intervals
    }
    if torch.any(std <= 0) or any(torch.any(value <= 0) for value in diff_std.values()):
        raise ValueError("normalization standard deviations must be positive")
    constant_indices = [index for index, name in enumerate(variables) if name in CONSTANTS]
    initial = torch.from_numpy(read_h5_state(input_path, variables)).unsqueeze(0).to(device)

    def advance(physical, interval_hours):
        interval = torch.full((1,), interval_hours / 10.0, device=device, dtype=torch.float32)
        increment = net((physical - mean) / std, variables, interval)
        if constant_indices:
            increment[:, constant_indices] = 0.0
        return physical + increment.float() * diff_std[interval_hours]

    states = greedy_states(initial, lead_hours, cadence, intervals, advance, device)
    metadata = {
        "model_id": model_spec["id"], "label": model_spec["label"], "kind": "weaver",
        "config": str(config_path), "checkpoint": str(checkpoint_path), "input_h5": str(input_path),
        "lead_hours": list(range(0, lead_hours + 1, cadence)), "native_policy": "greedy",
        "available_intervals_hours": intervals,
    }
    tracking_archive(output_path, states, variables, np.load(statistics_dir / "lat.npy", allow_pickle=False),
                     np.load(statistics_dir / "lon.npy", allow_pickle=False), metadata)


def build_stormer_variant(model_spec, variant, device):
    """Load one interval-specific Stormer-family checkpoint."""

    project_dir = resolve_case_path(model_spec["project_dir"]).resolve()
    config_path = resolve_case_path(variant.get("config", model_spec["config"])).resolve()
    checkpoint_path = resolve_case_path(variant.get("checkpoint", model_spec["checkpoint"])).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    sys.path.insert(0, str(project_dir))
    os.chdir(project_dir)
    from torchvision.transforms import Normalize
    from stormer.models.iterative_module import GlobalForecastIterativeModule

    cfg = load_yaml(config_path)
    net_cfg = cfg["model"]["net"]
    module_name, class_name = net_cfg["class_path"].rsplit(".", 1)
    net = getattr(importlib.import_module(module_name), class_name)(**net_cfg["init_args"])
    model = GlobalForecastIterativeModule(net, **{key: value for key, value in cfg["model"].items() if key != "net"})
    strict_load(model, checkpoint_path, prefixes=("model.",))
    model = model.to(device).eval()
    variables = list(cfg["data"]["variables"])
    data_root = resolve_model_path(project_dir, cfg["data"]["root_dir"])
    mean = ordered_statistics(data_root, variables, "normalize_mean.npz")
    std = ordered_statistics(data_root, variables, "normalize_std.npz")
    trained = [int(value) for value in cfg["data"]["list_train_intervals"]]
    transforms = {}
    for interval in trained:
        transforms[interval] = Normalize(np.zeros_like(std), ordered_statistics(data_root, variables, f"normalize_diff_std_{interval}.npz"))
    model.set_lat_lon(np.load(data_root / "lat.npy", allow_pickle=False), np.load(data_root / "lon.npy", allow_pickle=False))
    model.set_transforms(Normalize(mean, std), transforms)
    model.set_base_intervals_and_lead_times(trained, list(range(min(trained), 241, min(trained))))
    return model, variables, data_root, str(config_path), str(checkpoint_path)


def run_stormer_native(model_spec, cfg, input_path, output_path, lead_hours, cadence, device):
    policy = model_spec["native_policy"]
    intervals = sorted({int(value) for value in policy["intervals"]})
    variants = {int(key): value for key, value in policy.get("variants", {}).items()}
    loaded, instances = {}, {}
    for interval in intervals:
        variant = variants.get(interval, {})
        signature = (str(variant.get("config", model_spec["config"])),
                     str(variant.get("checkpoint", model_spec["checkpoint"])))
        if signature not in instances:
            instances[signature] = build_stormer_variant(model_spec, variant, device)
        loaded[interval] = instances[signature]
    first_model, variables, data_root, _, _ = loaded[intervals[0]]
    if any(item[1] != variables or item[2] != data_root for item in loaded.values()):
        raise ValueError(f"{model_spec['id']} native variants must share variables and data root")
    initial = torch.from_numpy(read_h5_state(input_path, variables)).unsqueeze(0).to(device)

    def advance(physical, interval_hours):
        model = loaded[interval_hours][0]
        current = model.inp_transform(physical)
        interval = torch.full((1,), interval_hours / 10.0, device=device, dtype=current.dtype)
        increment = model(current, variables, interval)
        increment = model.replace_constant(increment, variables)
        return model.reverse_inp_transform(current) + model.reverse_diff_transform[interval_hours](increment)

    states = greedy_states(initial, lead_hours, cadence, intervals, advance, device)
    metadata = {
        "model_id": model_spec["id"], "label": model_spec["label"], "kind": "stormer",
        "input_h5": str(input_path), "lead_hours": list(range(0, lead_hours + 1, cadence)),
        "native_policy": "greedy", "available_intervals_hours": intervals,
        "variants": {str(interval): {"config": loaded[interval][3], "checkpoint": loaded[interval][4]} for interval in intervals},
    }
    tracking_archive(output_path, states, variables, np.load(data_root / "lat.npy", allow_pickle=False),
                     np.load(data_root / "lon.npy", allow_pickle=False), metadata)


def greedy_states(initial, lead_hours, cadence, intervals, advance, device):
    """Memoized greedy forecast tree, returning every requested 6-hour state."""

    cache = {0: initial}

    def get_state(lead):
        if lead not in cache:
            interval = greedy_last_step(lead, intervals)
            cache[lead] = advance(get_state(lead - interval), interval)
        return cache[lead]

    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return [get_state(lead)[0].detach().float().cpu().numpy() for lead in range(0, lead_hours + 1, cadence)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE_DIR / "case_native_policy.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit this job to a GPU allocation")
    case = load_yaml(args.case)
    model_spec = select_model(case, args.model)
    if "native_policy" not in model_spec:
        raise ValueError(f"{args.model} has no native_policy")
    input_path = resolve_case_path(case["storm"]["input_h5"])
    output_path = args.output or WEAVER_ROOT / case["output_dir"] / "forecasts" / f"{args.model}.npz"
    lead_hours, cadence = int(case["forecast"]["lead_hours"]), int(case["forecast"]["step_hours"])
    cfg = load_yaml(resolve_case_path(model_spec["config"]))
    device = torch.device(args.device)
    print(f"model={args.model} native intervals={model_spec['native_policy']['intervals']}")
    if model_spec["kind"] == "weaver":
        run_weaver_native(model_spec, cfg, input_path, output_path, lead_hours, cadence, device)
    else:
        run_stormer_native(model_spec, cfg, input_path, output_path, lead_hours, cadence, device)
    print(f"saved native-policy tracker fields: {output_path}")


if __name__ == "__main__":
    main()
