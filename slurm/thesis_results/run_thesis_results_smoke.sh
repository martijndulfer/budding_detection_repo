#!/usr/bin/env bash
#SBATCH --job-name=thesis_smoke
#SBATCH --partition=regularshort
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_smoke_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_smoke_%j.log
#SBATCH --export=ALL

# Smoke test: max 2 combinatorial splits, optional single condition filters.

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

export MAX_COMBINATIONS="${MAX_COMBINATIONS:-2}"
export ONLY_CROP_DETAIL="${ONLY_CROP_DETAIL:-crop_percentile}"
export ONLY_TRACK_VERSION="${ONLY_TRACK_VERSION:-merged}"

thesis_prepare_inputs
thesis_run_suite

echo "Smoke complete: ${THESIS_SUITE_OUT}"
