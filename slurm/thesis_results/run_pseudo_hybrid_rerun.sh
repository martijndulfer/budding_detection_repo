#!/usr/bin/env bash
#SBATCH --job-name=thesis_pseudo_rerun
#SBATCH --partition=regularshort
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_pseudo_rerun_%j.log
#SBATCH --error=/scratch/%u/runtime_data/yeast/slurm_logs/thesis_pseudo_rerun_%j.log
#SBATCH --export=ALL

# Rerun pseudo + hybrid model families with fixed ee6 ExtraTrees training.
#
#   sbatch slurm/thesis_results/run_pseudo_hybrid_rerun.sh
#
# Optional:
#   OUT_ROOT=/scratch/$USER/runtime_data/yeast/thesis_results/experiment_30039765
#   ONLY_CROP_DETAIL=crop_otsu
#   ONLY_TRACK_VERSION=unmerged

set -euo pipefail
exec 2>&1

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
source "${WORK_DIR}/slurm/thesis_results/_common.sh"

export OUT_ROOT="${OUT_ROOT:-/scratch/${USER}/runtime_data/yeast/thesis_results/experiment_30039765}"
export ONLY_MODEL_FAMILY="${ONLY_MODEL_FAMILY:-pseudo_extra_trees_q50,pseudo_extra_trees_q75,pseudo_extra_trees_q90,hybrid_extra_trees_q75_w05}"
export OVERWRITE=1
# Do not rebuild upstream candidates; only retrain affected model families.
unset REBUILD_UPSTREAM || true

thesis_prepare_inputs

config_path="${THESIS_EXPERIMENT_ROOT}/inputs/config_resolved.yaml"
CMD=(
  python -m mother_assignment.thesis_results.cli
  --config "$config_path"
  --out "$THESIS_SUITE_OUT"
  --experiment-root "$THESIS_EXPERIMENT_ROOT"
  --overwrite
  --only-model-family "$ONLY_MODEL_FAMILY"
  --n-bootstrap 1000
)
[[ -n "${ONLY_CROP_DETAIL:-}" ]] && CMD+=(--only-crop-detail "$ONLY_CROP_DETAIL")
[[ -n "${ONLY_TRACK_VERSION:-}" ]] && CMD+=(--only-track-version "$ONLY_TRACK_VERSION")

echo "Command: ${CMD[*]}"
"${CMD[@]}"

echo ""
echo "Done."
echo "  Experiment: ${THESIS_EXPERIMENT_ROOT}"
echo "  Suite:      ${THESIS_SUITE_OUT}"
echo "  Audit:      ${THESIS_SUITE_OUT}/feature_set_audit_all_conditions.csv"
