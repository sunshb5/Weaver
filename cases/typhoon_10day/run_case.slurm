#!/usr/bin/env bash
#SBATCH --job-name=weaver-tc10d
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

# Complete, single-GPU case workflow.  It deliberately launches each model in
# a separate Python process so similarly named `stormer` packages never share
# an import cache.  Do not execute this on a login node.
set -euo pipefail

# `sbatch` copies the submission script into its spool directory on this
# cluster, so BASH_SOURCE cannot be used to locate the checked-out case.
CASE_DIR="${SLURM_SUBMIT_DIR:-/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day}"
WEAVER_ROOT="$(cd "${CASE_DIR}/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-sunshb5}"
CONDA_BIN="${CONDA_BIN:-/public_hw/software/apps/anaconda/anaconda3/bin/conda}"
CASE_FILE="${CASE_FILE:-${CASE_DIR}/case.yaml}"

# Main-table comparison plus ARROW-MoE, which is a current experimental
# baseline. The six curves are all coloured and included in the table.
MODEL_IDS="${MODEL_IDS:-weaver stormer afno pangu graphcast arrow_moe}"

cd "${WEAVER_ROOT}"
export PYTHONPATH="${WEAVER_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

IBTRACS_FILE="${CASE_DIR}/data/ibtracs/ibtracs.WP.list.v04r01.csv"
if [[ ! -s "${IBTRACS_FILE}" ]]; then
  printf 'Missing %s. Run %s/download_ibtracs.sh before submitting.\n' "${IBTRACS_FILE}" "${CASE_DIR}" >&2
  exit 2
fi

for model_id in ${MODEL_IDS}; do
  printf '\n===== Forecasting %s =====\n' "${model_id}"
  srun "${CONDA_BIN}" run -n "${CONDA_ENV}" --no-capture-output \
    python "${CASE_DIR}/forecast_case.py" --case "${CASE_FILE}" --model "${model_id}"
done

printf '\n===== Tracking, plotting, and reporting =====\n'
srun "${CONDA_BIN}" run -n "${CONDA_ENV}" --no-capture-output \
  python "${CASE_DIR}/analyze_case.py" --case "${CASE_FILE}" --models ${MODEL_IDS}
