#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="/public_hw/home/ias_qling/sunshb"
PYTHON=(/public_hw/software/apps/anaconda/anaconda3/bin/conda run -n sunshb5 --no-capture-output python)
FORECAST="${ROOT}/weaver_core/cases/typhoon_10day/forecast_case.py"
ANALYZE="${ROOT}/weaver_core/cases/typhoon_10day/analyze_case.py"
CASE_ROOT="${ROOT}/weaver_core/cases/typhoon_strategy_updated/cases"

cases=(
  "case_jelawat_2018.yaml"
  "case_soulik_2018.yaml"
  "case_trami_2018.yaml"
  "case_usagi_2018.yaml"
  "case_man_yi_2018.yaml"
)
models=(
  weaver weaver_hierarchy_24_12_6 weaver_divisible_interval
  stormer afno pangu graphcast arrow_moe
)

case="${cases[$((SLURM_ARRAY_TASK_ID - 1))]}"
case_path="${CASE_ROOT}/${case}"
echo "case=${case} node=${HOSTNAME}"
for model in "${models[@]}"; do
  "${PYTHON[@]}" "${FORECAST}" --case "${case_path}" --model "${model}"
done
"${PYTHON[@]}" "${ANALYZE}" --case "${case_path}"
