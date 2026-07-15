#!/usr/bin/env bash
#SBATCH --time=02:00:00
#SBATCH --mem=16gb
#SBATCH --cpus-per-task=4
#SBATCH --job-name=stable_prune
#SBATCH --output=/scratch/%u/runtime_data/yeast/slurm_logs/%x_%j.log

# ==============================================================================
# Data-driven stable-v3 pruning: nested 5/10/15/20 + optional LOMO size curve
# ==============================================================================
#
# Usage:
#   sbatch scripts/slurm_analyze_stable_v3_pruning.sh
#   RUN_LOMO=1 sbatch scripts/slurm_analyze_stable_v3_pruning.sh
# ==============================================================================

set -euo pipefail
exec 2>&1

module load Python/3.13.1-GCCcore-14.2.0
module load GCCcore/10.2.0
source "/scratch/${USER}/venv/budding_detection/bin/activate"

WORK_DIR="${BUDDING_DETECTION_ROOT:-${SLURM_SUBMIT_DIR:-${HOME}/budding_detection}}"
cd "$WORK_DIR"
export PYTHONPATH="$WORK_DIR:$WORK_DIR/pipeline/lineages:${PYTHONPATH:-}"

ANALYSIS_RUN_ROOT="${ANALYSIS_RUN_ROOT:-/scratch/${USER}/runtime_data/yeast/experiments/bio_robust_comparison_29351771}"
OUT_DIR="${OUT_DIR:-$ANALYSIS_RUN_ROOT/pruning_analysis}"
BASELINE_FEATURE_SET="${BASELINE_FEATURE_SET:-bio_core_8}"
FULL_FEATURE_SET="${FULL_FEATURE_SET:-stable_features_v3}"
MODEL="${MODEL:-pairwise_logreg}"
RUN_LOMO="${RUN_LOMO:-1}"
REUSE_CANDIDATES_LABELLED_CSV="${REUSE_CANDIDATES_LABELLED_CSV:-/scratch/${USER}/runtime_data/yeast/experiments/bio_lomo_feature_sets_29345072/interpretable_candidates_anchor_labelled.csv}"

echo "Analysis run root: $ANALYSIS_RUN_ROOT"
echo "Output dir:        $OUT_DIR"
echo "RUN_LOMO:          $RUN_LOMO"

ANALYZE_ARGS=(
  --run-root "$ANALYSIS_RUN_ROOT"
  --out "$OUT_DIR"
  --baseline-feature-set "$BASELINE_FEATURE_SET"
  --full-feature-set "$FULL_FEATURE_SET"
  --model "$MODEL"
  --prune-size 5
  --prune-size 10
  --prune-size 15
  --prune-size 20
)
if [[ "$RUN_LOMO" == "1" ]]; then
  ANALYZE_ARGS+=(--run-lomo --candidates "$REUSE_CANDIDATES_LABELLED_CSV")
fi

python -m mother_assignment.experiments.analyze_stable_v3_pruning "${ANALYZE_ARGS[@]}"

echo "Done: $OUT_DIR/STABLE_PRUNED_ANALYSIS.md"
echo "      $OUT_DIR/lomo_size_curve.csv"
