#!/usr/bin/env python3
"""Materialise independent fixed-6h case files from the approved manifest."""
import copy
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
base = ROOT / "cases/typhoon_10day/case.yaml"
with base.open() as handle:
    template = yaml.safe_load(handle)
with (HERE / "storm_manifest.yaml").open() as handle:
    entries = yaml.safe_load(handle)["cases"]
out = HERE / "generated"
out.mkdir(parents=True, exist_ok=True)
for entry in entries:
    if entry["id"] == "yutu_2018":
        continue
    case = copy.deepcopy(template)
    case["case_id"] = f"{entry['id']}_main_table_10day"
    case["storm"].update({key: entry[key] for key in ("name", "start_time", "input_h5")})
    case["output_dir"] = f"cases/typhoon_multi_10day/outputs/{entry['id']}"
    with (out / f"case_{entry['id']}.yaml").open("w") as handle:
        yaml.safe_dump(case, handle, sort_keys=False)
