#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="/public_hw/home/ias_qling/sunshb"
PYTHON=(/public_hw/software/apps/anaconda/anaconda3/bin/conda run -n sunshb5 --no-capture-output python)
FORECAST="${ROOT}/weaver_core/cases/typhoon_10day/forecast_case.py"
ANALYZE="${ROOT}/weaver_core/cases/typhoon_10day/analyze_case.py"

cases=(
  "case_yutu_2018_main_table.yaml"
  "case_maria_2018.yaml"
  "case_jebi_2018.yaml"
  "case_mangkhut_2018.yaml"
  "case_kong_rey_2018.yaml"
)
models=(weaver_hierarchy_24_12_6 weaver_divisible_interval)

for case in "${cases[@]}"; do
  case_path="${ROOT}/weaver_core/cases/typhoon_strategy_updated/cases/${case}"
  for model in "${models[@]}"; do
    "${PYTHON[@]}" "${FORECAST}" --case "${case_path}" --model "${model}"
  done
done

for case in "${cases[@]}"; do
  case_path="${ROOT}/weaver_core/cases/typhoon_strategy_updated/cases/${case}"
  "${PYTHON[@]}" "${ANALYZE}" --case "${case_path}"
done
