#!/usr/bin/env bash
#SBATCH --job-name=weaver-ibtracs
#SBATCH --partition=NV_H100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day/slurm-%x-%j.out
#SBATCH --error=/public_hw/home/ias_qling/sunshb/weaver_core/cases/typhoon_10day/slurm-%x-%j.err

set -euo pipefail
CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${CASE_DIR}"
bash download_ibtracs.sh
