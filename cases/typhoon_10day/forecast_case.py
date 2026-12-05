#!/usr/bin/env python3
"""Generate one common 6-hourly, 0--240 h forecast archive for a case model.

Run this script only in a GPU allocation.  The archive intentionally keeps
only fields used by the Pangu-Weather-style tracker, rather than storing all
71 fields at all 41 lead times.
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml


CASE_DIR = Path(__file__).resolve().parent
WEAVER_ROOT = CASE_DIR.parents[1]
WORKSPACE_ROOT = WEAVER_ROOT.parent
TRACK_FIELDS = (
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "geopotential_200",
    "geopotential_850",
    "u_component_of_wind_850",
    "v_component_of_wind_850",
    "land_sea_mask",
)
CONSTANTS = {"geopotential_at_surface", "land_sea_mask"}
WEAVER_MULTI_INTERVAL_STRATEGIES = {
    "three_schedule_ensemble",
    "hierarchy_24_12_6",
    "divisible_interval_ensemble",
}


def resolve_case_path(value):
    """Resolve a case-YAML path relative to the workspace root."""

    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def resolve_model_path(project_dir, value):
    path = Path(value)
    return path if path.is_absolute() else project_dir / path


def load_yaml(path):
    """Load YAML and expand the simple ${section.key} references used here."""

    with Path(path).open() as handle:
        raw = yaml.safe_load(handle)

    def expand(value, root):
        if isinstance(value, dict):
            return {key: expand(item, root) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item, root) for item in value]
        if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            resolved = root
            for key in value[2:-1].split("."):
                resolved = resolved[key]
            return resolved
        return value

    return expand(raw, raw)


def select_model(case, model_id):
    for model in case["models"]:
        if model["id"] == model_id:
            return model
    available = ", ".join(model["id"] for model in case["models"])
    raise KeyError(f"unknown model {model_id!r}; choose one of: {available}")


def ordered_statistics(directory, variables, filename):
    path = Path(directory) / filename
    if not path.is_file():
        raise FileNotFoundError(f"statistics file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = [name for name in variables if name not in archive]
        if missing:
            raise KeyError(f"{path} misses variables: {missing}")
        values = np.concatenate(
            [np.asarray(archive[name]).reshape(-1) for name in variables]
        ).astype(np.float32)
    if values.shape != (len(variables),):
        raise ValueError(f"{path} must contain one scalar per variable, got {values.shape}")
    return values


def read_h5_state(path, variables):
    with h5py.File(path, "r") as handle:
        if "input" not in handle:
            raise KeyError(f"{path} has no input group")
        group = handle["input"]
        missing = [name for name in variables if name not in group]
        if missing:
            raise KeyError(f"{path} misses variables: {missing}")
        state = np.stack([np.asarray(group[name], dtype=np.float32) for name in variables])
    if state.ndim != 3 or state.shape[1:] != (128, 256):
        raise ValueError(f"expected (V, 128, 256) HDF5 state, got {state.shape}")
    if not np.isfinite(state).all():
        raise ValueError(f"input state contains non-finite values: {path}")
    return state


def strict_load(module, checkpoint_path, prefixes):
    """Load a checkpoint without allowing missing or unexpected parameters."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("state_dict", checkpoint)
    normalized = {}
    for name, value in state_dict.items():
        new_name = name
        for prefix in prefixes:
            if new_name.startswith(prefix):
                new_name = new_name[len(prefix):]
                break
        if new_name in normalized:
            raise RuntimeError(f"duplicate key after prefix removal: {new_name}")
        normalized[new_name] = value
    missing, unexpected = module.load_state_dict(normalized, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "checkpoint/model mismatch; refusing to use partially initialized weights: "
            f"missing={missing[:20]} (total {len(missing)}), "
            f"unexpected={unexpected[:20]} (total {len(unexpected)})"
        )


def tracking_archive(output_path, states, variables, lat, lon, metadata):
    """Persist just the seven dynamic tracker fields plus the shared land mask."""

    index = {name: position for position, name in enumerate(variables)}
    missing = [name for name in TRACK_FIELDS if name not in index]
    if missing:
        raise KeyError(f"model input does not contain tracking fields: {missing}")
    dynamic = {
        name: np.stack([state[index[name]] for state in states]).astype(np.float32)
        for name in TRACK_FIELDS
        if name != "land_sea_mask"
    }
    dynamic["land_sea_mask"] = states[0][index["land_sea_mask"]].astype(np.float32)
    dynamic["lead_hours"] = np.asarray(metadata["lead_hours"], dtype=np.int16)
    dynamic["lat"] = np.asarray(lat, dtype=np.float32)
    dynamic["lon"] = np.asarray(lon, dtype=np.float32)
    dynamic["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dynamic)


def run_weaver(model_spec, cfg, input_path, output_path, lead_hours, step_hours, device):
    project_dir = resolve_case_path(model_spec["project_dir"]).resolve()
    config_path = resolve_case_path(model_spec["config"]).resolve()
    checkpoint_path = resolve_case_path(model_spec["checkpoint"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    sys.path.insert(0, str(project_dir))
    os.chdir(project_dir)

    net_cfg = cfg["model"]["net"]
    init_args = dict(net_cfg["init_args"])
    # The public config stores these relative to the project root.
    for key in ("region_map_path", "region_prior_init_path"):
        if key in init_args:
            init_args[key] = str(resolve_model_path(project_dir, init_args[key]))
    module_name, class_name = net_cfg["class_path"].rsplit(".", 1)
    net = getattr(importlib.import_module(module_name), class_name)(**init_args)
    strict_load(net, checkpoint_path, prefixes=("model.net.", "net.", "model."))
    net = net.to(device).eval()

    variables = list(cfg["data"]["variables"])
    statistics_dir = resolve_model_path(project_dir, cfg["data"]["statistics_dir"])
    mean = torch.from_numpy(ordered_statistics(statistics_dir, variables, "normalize_mean.npz"))
    std = torch.from_numpy(ordered_statistics(statistics_dir, variables, "normalize_std.npz"))
    strategy = model_spec.get("rollout_strategy", "three_schedule_ensemble")
    strategy_intervals = (6, 12, 24) if strategy in WEAVER_MULTI_INTERVAL_STRATEGIES else (step_hours,)
    diff_std = {
        interval: torch.from_numpy(
            ordered_statistics(statistics_dir, variables, f"normalize_diff_std_{interval}.npz")
        )
        for interval in strategy_intervals
    }
    if torch.any(std <= 0) or any(torch.any(value <= 0) for value in diff_std.values()):
        raise ValueError("normalization standard deviations must be positive")
    mean, std = [value.view(1, -1, 1, 1).to(device) for value in (mean, std)]
    diff_std = {interval: value.view(1, -1, 1, 1).to(device) for interval, value in diff_std.items()}
    initial = torch.from_numpy(read_h5_state(input_path, variables)).unsqueeze(0).to(device)
    constant_indices = [index for index, name in enumerate(variables) if name in CONSTANTS]

    def advance(physical, interval_hours):
        interval = torch.full((1,), interval_hours / 10.0, device=device, dtype=torch.float32)
        increment = net((physical - mean) / std, variables, interval)
        if constant_indices:
            increment[:, constant_indices] = 0.0
        return physical + increment.float() * diff_std[interval_hours]

    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        if strategy == "fixed_6h":
            current = initial
            states = [current[0].detach().float().cpu().numpy()]
            for _ in range(lead_hours // step_hours):
                current = advance(current, step_hours)
                states.append(current[0].detach().float().cpu().numpy())
        elif strategy in WEAVER_MULTI_INTERVAL_STRATEGIES:
            if step_hours != 6:
                raise ValueError(f"{strategy} requires a 6 h output cadence")
            pure = {interval: {0: initial} for interval in strategy_intervals}
            for interval in strategy_intervals:
                for lead in range(interval, lead_hours + 1, interval):
                    pure[interval][lead] = advance(pure[interval][lead - interval], interval)
            leads = range(0, lead_hours + 1, step_hours)
            if strategy == "hierarchy_24_12_6":
                # Longest-available interval first.  At a 6-hour output time,
                # start from the latest pure 24-hour state and fill the
                # remainder with 12-hour and then 6-hour calls.
                states = []
                for lead in leads:
                    anchor24 = lead - lead % 24
                    state = pure[24][anchor24]
                    remainder = lead % 24
                    if remainder >= 12:
                        state = advance(state, 12)
                        remainder -= 12
                    if remainder:
                        state = advance(state, 6)
                    states.append(state[0].detach().float().cpu().numpy())
            elif strategy == "divisible_interval_ensemble":
                # Average only the pure paths whose interval divides the
                # requested lead.  This is intentionally different from the
                # three-schedule policy, which always uses all three paths
                # after constructing hierarchical remainders.
                states = []
                for lead in leads:
                    members = [pure[interval][lead]
                               for interval in strategy_intervals
                               if lead % interval == 0]
                    states.append(torch.stack(members).mean(0)[0].detach().float().cpu().numpy())
            else:
                states = []
                for lead in leads:
                    anchor12 = lead - lead % 12
                    state12 = pure[12][anchor12]
                    if lead % 12:
                        state12 = advance(state12, 6)
                    anchor24 = lead - lead % 24
                    state24 = pure[24][anchor24]
                    remainder = lead % 24
                    if remainder >= 12:
                        state24 = advance(state24, 12)
                        remainder -= 12
                    if remainder:
                        state24 = advance(state24, 6)
                    ensemble = torch.stack((pure[6][lead], state12, state24)).mean(0)
                    states.append(ensemble[0].detach().float().cpu().numpy())
        else:
            raise ValueError(f"unsupported Weaver rollout_strategy: {strategy}")

    lat = np.load(statistics_dir / "lat.npy", allow_pickle=False)
    lon = np.load(statistics_dir / "lon.npy", allow_pickle=False)
    metadata = {
        "model_id": model_spec["id"], "label": model_spec["label"],
        "kind": "weaver", "config": str(config_path), "checkpoint": str(checkpoint_path),
        "input_h5": str(input_path), "lead_hours": list(range(0, lead_hours + 1, step_hours)),
        "rollout_interval_hours": step_hours, "rollout_strategy": strategy,
        "available_intervals_hours": list(strategy_intervals),
    }
    tracking_archive(output_path, states, variables, lat, lon, metadata)


def run_stormer(model_spec, cfg, input_path, output_path, lead_hours, step_hours, device):
    project_dir = resolve_case_path(model_spec["project_dir"]).resolve()
    checkpoint_path = resolve_case_path(model_spec["checkpoint"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    sys.path.insert(0, str(project_dir))
    os.chdir(project_dir)
    from torchvision.transforms import Normalize
    from stormer.models.iterative_module import GlobalForecastIterativeModule

    net_cfg = cfg["model"]["net"]
    module_name, class_name = net_cfg["class_path"].rsplit(".", 1)
    net = getattr(importlib.import_module(module_name), class_name)(**net_cfg["init_args"])
    model_kwargs = {key: value for key, value in cfg["model"].items() if key != "net"}
    model = GlobalForecastIterativeModule(net, **model_kwargs)
    strict_load(model, checkpoint_path, prefixes=("model.",))
    model = model.to(device).eval()

    variables = list(cfg["data"]["variables"])
    data_root = resolve_model_path(project_dir, cfg["data"]["root_dir"])
    mean = ordered_statistics(data_root, variables, "normalize_mean.npz")
    std = ordered_statistics(data_root, variables, "normalize_std.npz")
    if np.any(std <= 0):
        raise ValueError("normalize_std.npz contains a non-positive value")
    list_intervals = list(cfg["data"]["list_train_intervals"])
    diff_transforms = {}
    for interval in list_intervals:
        diff_std = ordered_statistics(data_root, variables, f"normalize_diff_std_{interval}.npz")
        if np.any(diff_std <= 0):
            raise ValueError(f"non-positive {interval} h difference standard deviation")
        diff_transforms[interval] = Normalize(np.zeros_like(diff_std), diff_std)
    if step_hours not in diff_transforms:
        raise ValueError(f"{model_spec['id']} was not trained for {step_hours} h increments")
    model.set_lat_lon(
        np.load(data_root / "lat.npy", allow_pickle=False),
        np.load(data_root / "lon.npy", allow_pickle=False),
    )
    model.set_transforms(Normalize(mean, std), diff_transforms)
    model.set_base_intervals_and_lead_times(list_intervals, list(range(step_hours, lead_hours + 1, step_hours)))

    strategy = model_spec.get("rollout_strategy", "fixed_6h")
    strategy_intervals = (6, 12, 24) if strategy == "three_schedule_ensemble" else (step_hours,)
    missing_intervals = [interval for interval in strategy_intervals if interval not in diff_transforms]
    if missing_intervals:
        raise ValueError(
            f"{model_spec['id']} lacks normalization for rollout intervals {missing_intervals}"
        )
    initial = torch.from_numpy(read_h5_state(input_path, variables)).unsqueeze(0).to(device)

    def advance(physical, interval_hours):
        current = model.inp_transform(physical)
        interval = torch.full((1,), interval_hours / 10.0, device=device, dtype=current.dtype)
        increment = model(current, variables, interval)
        increment = model.replace_constant(increment, variables)
        return model.reverse_inp_transform(current) + model.reverse_diff_transform[interval_hours](increment)

    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        if strategy == "fixed_6h":
            physical = initial
            states = [physical[0].detach().float().cpu().numpy()]
            for _ in range(lead_hours // step_hours):
                physical = advance(physical, step_hours)
                states.append(physical[0].detach().float().cpu().numpy())
        elif strategy == "three_schedule_ensemble":
            if step_hours != 6:
                raise ValueError("three_schedule_ensemble requires a 6 h output cadence")
            pure = {interval: {0: initial} for interval in strategy_intervals}
            for interval in strategy_intervals:
                for lead in range(interval, lead_hours + 1, interval):
                    pure[interval][lead] = advance(pure[interval][lead - interval], interval)
            states = []
            for lead in range(0, lead_hours + 1, step_hours):
                anchor12 = lead - lead % 12
                state12 = pure[12][anchor12]
                if lead % 12:
                    state12 = advance(state12, 6)
                anchor24 = lead - lead % 24
                state24 = pure[24][anchor24]
                remainder = lead % 24
                if remainder >= 12:
                    state24 = advance(state24, 12)
                    remainder -= 12
                if remainder:
                    state24 = advance(state24, 6)
                ensemble = torch.stack((pure[6][lead], state12, state24)).mean(0)
                states.append(ensemble[0].detach().float().cpu().numpy())
        else:
            raise ValueError(f"unsupported {model_spec['id']} rollout_strategy: {strategy}")

    metadata = {
        "model_id": model_spec["id"], "label": model_spec["label"],
        "kind": "stormer", "config": str(resolve_case_path(model_spec["config"])),
        "checkpoint": str(checkpoint_path), "input_h5": str(input_path),
        "lead_hours": list(range(0, lead_hours + 1, step_hours)),
        "rollout_interval_hours": step_hours, "rollout_strategy": strategy,
    }
    tracking_archive(
        output_path, states, variables,
        np.load(data_root / "lat.npy", allow_pickle=False),
        np.load(data_root / "lon.npy", allow_pickle=False), metadata,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE_DIR / "case.yaml")
    parser.add_argument("--model", required=True, help="model id from case.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; submit this job to a GPU allocation")

    case = load_yaml(args.case)
    model_spec = select_model(case, args.model)
    config_path = resolve_case_path(model_spec["config"])
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    input_path = resolve_case_path(case["storm"]["input_h5"])
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_dir = WEAVER_ROOT / case["output_dir"] / "forecasts"
    output_path = args.output or output_dir / f"{model_spec['id']}.npz"
    forecast_cfg = case["forecast"]
    lead_hours = int(forecast_cfg["lead_hours"])
    step_hours = int(forecast_cfg["rollout_interval_hours"])
    if lead_hours <= 0 or lead_hours % step_hours:
        raise ValueError("lead_hours must be a positive multiple of rollout_interval_hours")
    cfg = load_yaml(config_path)
    device = torch.device(args.device)
    print(f"model={model_spec['id']} kind={model_spec['kind']} input={input_path}")
    if model_spec["kind"] == "weaver":
        run_weaver(model_spec, cfg, input_path, output_path, lead_hours, step_hours, device)
    elif model_spec["kind"] == "stormer":
        if model_spec.get("rollout_strategy") == "pangu_greedy":
            # Keep the established native-policy implementation as the single
            # source of truth for mixed 24/6-hour Pangu composition.
            from forecast_native_policy import run_stormer_native
            run_stormer_native(model_spec, cfg, input_path, output_path,
                               lead_hours, step_hours, device)
        else:
            run_stormer(model_spec, cfg, input_path, output_path, lead_hours, step_hours, device)
    else:
        raise ValueError(f"unsupported model kind: {model_spec['kind']}")
    print(f"saved tracker fields: {output_path}")


if __name__ == "__main__":
    main()
