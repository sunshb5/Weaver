#!/usr/bin/env bash
#SBATCH --job-name=weaver-tc10d-native
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --chdir=/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day
#SBATCH --output=/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day/slurm-%x-%j.out
#SBATCH --error=/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day/slurm-%x-%j.err

# Additional model-native-policy workflow.  It intentionally writes only to
# outputs/yutu_2018_native_policy and never replaces the fixed-6h comparison.
set -euo pipefail
CASE_DIR="${SLURM_SUBMIT_DIR:-/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day}"
WEAVER_ROOT="$(cd "${CASE_DIR}/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-sunshb5}"
CONDA_BIN="${CONDA_BIN:-/public_hw/software/apps/anaconda/anaconda3/bin/conda}"
CASE_FILE="${CASE_FILE:-${CASE_DIR}/case_native_policy.yaml}"
MODEL_IDS="${MODEL_IDS:-weaver stormer afno pangu graphcast arrow_moe}"

cd "${WEAVER_ROOT}"
export PYTHONPATH="${WEAVER_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

for model_id in ${MODEL_IDS}; do
  printf '\n===== Native-policy forecasting %s =====\n' "${model_id}"
  srun "${CONDA_BIN}" run -n "${CONDA_ENV}" --no-capture-output \
    python "${CASE_DIR}/forecast_native_policy.py" --case "${CASE_FILE}" --model "${model_id}"
done

printf '\n===== Tracking, plotting, and reporting =====\n'
srun "${CONDA_BIN}" run -n "${CONDA_ENV}" --no-capture-output \
  python "${CASE_DIR}/analyze_case.py" --case "${CASE_FILE}" --models ${MODEL_IDS}
