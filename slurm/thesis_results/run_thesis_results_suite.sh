#!/usr/bin/env bash
#SBATCH --job-name=thesis_results
#SBATCH --partition=regularshort
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_results_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_results_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Thesis results suite — full cross crop_detail x track_version evaluation
# ==============================================================================
#
#   sbatch slurm/thesis_results/run_thesis_results_suite.sh
#
# Optional:
#   OUT_ROOT=/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765
#   ONLY_CROP_DETAIL=crop_otsu
#   ONLY_TRACK_VERSION=unmerged
#   OVERWRITE=1              # retrain + rebuild candidate features (ee6 + deriv inline)
#   REBUILD_UPSTREAM=1       # rebuild candidates only (without forcing model overwrite)
#
# See slurm/thesis_results/README.md
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

# Reuse an existing experiment when set; otherwise slurm_prepare uses experiment_${SLURM_JOB_ID}.
export OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/thesis_results/experiment_30039765}"
export OVERWRITE="${OVERWRITE:-1}"

thesis_prepare_inputs
thesis_run_suite

echo ""
echo "Done."
echo "  Experiment: ${THESIS_EXPERIMENT_ROOT}"
echo "  Suite:      ${THESIS_SUITE_OUT}"
echo "  Reproduce:  ${THESIS_EXPERIMENT_ROOT}/reproduce.sh --reuse"
