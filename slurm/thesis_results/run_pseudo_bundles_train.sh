#!/usr/bin/env bash
#SBATCH --job-name=pseudo_train
#SBATCH --partition=regularshort
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/pseudo_train_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/pseudo_train_%j.log
#SBATCH --export=ALL

# ==============================================================================
# Train pseudo ExtraTrees bundles for mov1–mov6 (crop_otsu, unmerged tracks):
#   - 6 holdout-one LOMO folds per threshold (holdout_1__mov*)
#   - full_all_detected pooled bundles (Q50, Q75, Q90)
#
#   sbatch slurm/thesis_results/run_pseudo_bundles_train.sh
#
# Optional:
#   OVERWRITE=1          # retrain even if outputs exist
#   OUT_ROOT=/scratch/$USER/.../pseudo_bundles_<jobid>
# ==============================================================================

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

export SUITE_CONFIG="${SUITE_CONFIG:-${WORK_DIR}/pipeline/lineages/mother_assignment/thesis_results/thesis_pseudo_bundles_train.yaml}"
export ONLY_CROP_DETAIL="${ONLY_CROP_DETAIL:-crop_otsu}"
export ONLY_TRACK_VERSION="${ONLY_TRACK_VERSION:-unmerged}"

thesis_prepare_inputs
thesis_run_suite

echo ""
echo "Done."
echo "  Experiment: ${THESIS_EXPERIMENT_ROOT}"
echo "  Suite:      ${THESIS_SUITE_OUT}"
echo ""
echo "LOMO bundles (per threshold):"
echo "  ${THESIS_SUITE_OUT}/crop_otsu/tracks_unmerged/models/pseudo_extra_trees_q50/training/combinatorial_holdout_all_detected/bundles_by_split/holdout_1__mov*/"
echo "Production bundles (all movies):"
echo "  ${THESIS_SUITE_OUT}/crop_otsu/tracks_unmerged/models/pseudo_extra_trees_q{50,75,90}/training/full_all_detected/bundles/"
