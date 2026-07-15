#!/usr/bin/env bash
#SBATCH --job-name=thesis_cond
#SBATCH --partition=regularshort
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_cond_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_cond_%j.log
#SBATCH --export=ALL

# Train + evaluate one thesis_results condition (crop_detail x track_version).
# Skips upstream candidate rebuild — use when built_features for that condition exist.
#
#   ONLY_CROP_DETAIL=baseline ONLY_TRACK_VERSION=unmerged \
#     sbatch slurm/thesis_results/run_thesis_results_condition_train.sh
#
# Optional:
#   OUT_ROOT=/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765
#   OVERWRITE=1              # retrain all model families (default)
#   REUSE=1                  # skip complete model families
#   ONLY_MODEL_FAMILY=pairwise_logreg,supervised_extra_trees

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

: "${ONLY_CROP_DETAIL:?Set ONLY_CROP_DETAIL (e.g. baseline, crop_otsu)}"
: "${ONLY_TRACK_VERSION:?Set ONLY_TRACK_VERSION (unmerged or merged)}"

export OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/thesis_results/experiment_30039765}"
export OVERWRITE="${OVERWRITE:-1}"
export REBUILD_UPSTREAM="${REBUILD_UPSTREAM:-0}"
export VERIFY_ONLY="${VERIFY_ONLY:-1}"

thesis_prepare_inputs

config_path="${THESIS_EXPERIMENT_ROOT}/inputs/config_resolved.yaml"
if [[ ! -f "$config_path" ]]; then
  config_path="${SUITE_CONFIG:-$DEFAULT_SUITE_CONFIG}"
fi

CMD=(
  python -m mother_assignment.thesis_results.cli
  --config "$config_path"
  --out "$THESIS_SUITE_OUT"
  --experiment-root "$THESIS_EXPERIMENT_ROOT"
  --only-crop-detail "$ONLY_CROP_DETAIL"
  --only-track-version "$ONLY_TRACK_VERSION"
  --no-auto-build-upstream
  --no-rebuild-candidates-if-deriv-missing
  --n-bootstrap 1000
)
[[ "${OVERWRITE:-0}" == "1" ]] && CMD+=(--overwrite)
[[ "${REUSE:-0}" == "1" ]] && CMD+=(--reuse)
[[ -n "${ONLY_MODEL_FAMILY:-}" ]] && CMD+=(--only-model-family "$ONLY_MODEL_FAMILY")

echo "Condition train: ${ONLY_CROP_DETAIL} / ${ONLY_TRACK_VERSION}"
echo "Command: ${CMD[*]}"
"${CMD[@]}"

echo ""
echo "Done."
echo "  Experiment: ${THESIS_EXPERIMENT_ROOT}"
echo "  Suite:      ${THESIS_SUITE_OUT}/${ONLY_CROP_DETAIL}/tracks_${ONLY_TRACK_VERSION}"
