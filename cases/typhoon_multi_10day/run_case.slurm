#!/usr/bin/env bash
#SBATCH --job-name=weaver-tc-multi
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
set -euo pipefail
MULTI_DIR="${SLURM_SUBMIT_DIR:-/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_multi_10day}"
SINGLE_DIR="${MULTI_DIR}/../typhoon_10day"
CONDA_BIN=/public_hw/software/apps/anaconda/anaconda3/bin/conda
CASE_IDS="${CASE_IDS:?set one case id}"
MODEL_IDS="${MODEL_IDS:-weaver stormer afno pangu graphcast arrow_moe}"
cd "${SINGLE_DIR}"
"${CONDA_BIN}" run -n sunshb5 --no-capture-output python "${MULTI_DIR}/prepare_cases.py"
for id in ${CASE_IDS}; do
  case_file="${MULTI_DIR}/generated/case_${id}.yaml"
  for model in ${MODEL_IDS}; do
    "${CONDA_BIN}" run -n sunshb5 --no-capture-output python forecast_case.py --case "${case_file}" --model "${model}"
  done
  "${CONDA_BIN}" run -n sunshb5 --no-capture-output python analyze_case.py --case "${case_file}" --models ${MODEL_IDS}
done
